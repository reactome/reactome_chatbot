import asyncio
import logging
from typing import Any, NotRequired, cast

import openai
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import Runnable, RunnableConfig
from langchain_openai import ChatOpenAI
from langchain_openai.chat_models.base import OpenAIRefusalError
from langgraph.graph.state import StateGraph

from agent.history import recent
from agent.profiles.base import BaseGraphBuilder, BaseState
from agent.tasks.intent_classifier import (
    QueryIntent,
    SourceName,
    create_intent_classifier,
    resolve_active_sources,
)
from agent.tasks.safety_checker import SafetyCheck
from agent.tasks.unsafe_question import create_unsafe_answer_generator
from reactome_mcp.answer import (
    LiveReport,
    ToolCallingModel,
    answer_from_live_services,
)
from reactome_mcp.session import get_mcp_tools, is_configured
from retrievers.reactome.rag import create_reactome_rag
from retrievers.userguide.rag import create_userguide_rag
from util.embedding_environment import EmbeddingEnvironment

logger = logging.getLogger(__name__)


#: A tool that is never run: the startup probe only needs the request to carry one.
_PROBE_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "probe",
        "description": "Not used. Reply without calling it.",
        "parameters": {"type": "object", "properties": {}},
    },
}


def _refuses_tools_with_effort(exc: openai.BadRequestError) -> bool:
    """OpenAI's 400 for function tools sent with a reasoning effort it will not
    combine with them: "Function tools with reasoning_effort are not supported
    for gpt-6-luna in /v1/chat/completions. ... set reasoning_effort to 'none'."

    Recognised by the parameter it names, or by that wording. The effort itself
    has just been accepted without tools (`check_model`), so a refusal naming
    it here is about the two together.
    """
    return (
        getattr(exc, "param", None) == "reasoning_effort"
        or "function tools with reasoning_effort" in str(exc).lower()
    )


def _keep_effort(answer_llm: ChatOpenAI, exc: openai.APIError) -> None:
    """Log why the loop keeps the answer's effort, in the API's words."""
    logger.warning(
        "The live-data loop keeps reasoning effort %s: its startup check got " "%s: %s",
        answer_llm.reasoning_effort,
        type(exc).__name__,
        exc,
    )


def live_loop_model(answer_llm: BaseChatModel) -> BaseChatModel:
    """The live-data tool loop's copy of the answer model.

    It streams, as the RAG chains' copies do. Its reasoning effort is the
    answer's unless the model refuses function tools at that effort. gpt-6-luna
    on /v1/chat/completions accepts them only at "none", and on beta, 3 Dec
    2026, every live question failed with that 400 (spec 014's open item on
    live-data answers). Other models refuse "none" itself -- chat-latest, gpt-5,
    gpt-6-astra, gpt-6.1-sol and o3 (research R1) -- so "none" is not sent on
    a guess: one tool-bound request at startup asks the API, as `check_model`
    asks it about the effort, and only that refusal switches the loop to
    "none". The request is made only where the loop can run: an OpenAI model
    sent an effort, with the MCP configured.

    Any other outcome keeps the answer's effort and never stops startup: the
    loop is one path among several, and refusing to start over it would take
    the retrieval answers down too. A refusal for another reason is logged with
    the API's words; live questions then fail as they would have before.
    """
    live = answer_llm.model_copy(update={"streaming": True})
    if not isinstance(answer_llm, ChatOpenAI) or answer_llm.reasoning_effort is None:
        return live
    if not is_configured():
        return live
    try:
        answer_llm.bind_tools([_PROBE_TOOL]).invoke("Reply with the single word OK.")
    except openai.BadRequestError as exc:
        if _refuses_tools_with_effort(exc):
            logger.info(
                "The live-data loop sends reasoning effort none: the model "
                "refuses function tools at %s.",
                answer_llm.reasoning_effort,
            )
            return answer_llm.model_copy(
                update={"streaming": True, "reasoning_effort": "none"}
            )
        _keep_effort(answer_llm, exc)
    except openai.APIError as exc:
        _keep_effort(answer_llm, exc)
    return live


class ReactToMeState(BaseState):
    active_sources: list[SourceName]
    # True when a live tool call failed, so a caller can tell an upstream error from an empty result.
    # The answer text alone cannot show the difference.
    live_tool_failed: NotRequired[bool]


class ReactToMeGraphBuilder(BaseGraphBuilder):
    def __init__(
        self,
        llm: BaseChatModel,
        answer_llm: BaseChatModel,
        embedding: Embeddings,
    ) -> None:
        super().__init__(llm, embedding)
        # A streaming copy, the same way the RAG chains get theirs. The UI
        # displays only what the callback handler streams, so an answer
        # produced without streaming is invisible however correct it is.
        # Every round of the tool loop is an answer call: the last round's text
        # is the answer, and the rounds before it decide what it is built from.
        self.live_llm = live_loop_model(answer_llm)

        self.unsafe_answer_generator: Runnable = create_unsafe_answer_generator(
            answer_llm, streaming=True
        )

        self.rags: dict[SourceName, Runnable] = {
            "reactome": create_reactome_rag(
                llm,
                embedding,
                EmbeddingEnvironment.require_dir("reactome"),
                answer_llm=answer_llm,
                streaming=True,
            ),
        }
        self._available_sources: frozenset[SourceName] = frozenset({"reactome"})
        # The user guide retriever uses no model, so its only call is the answer.
        self._register_userguide_rag(answer_llm, embedding)

        # `live` is offered only where an MCP server is configured. The server
        # itself is started on the first question that needs it, not here:
        # construction is synchronous, and every caller that builds a graph
        # outside the app would otherwise have to know about the lifecycle.
        if is_configured():
            self._available_sources |= {"live"}
            logger.info("MCP configured; live Reactome lookups are available.")

        # Built only once the sources are known, so the prompt describes just
        # the destinations that exist. Offering one that is not wired up is
        # worse than not having it: the model routes there, and the fallback
        # answers as though it had been asked instead.
        self.intent_classifier: Runnable = create_intent_classifier(
            llm, self._available_sources
        )

        state_graph = StateGraph(ReactToMeState)
        state_graph.add_node("preprocess", self.preprocess)
        state_graph.add_node("model", self.generate_answer)
        state_graph.add_node("generate_unsafe_response", self.generate_unsafe_response)
        state_graph.add_node("postprocess", self.postprocess)
        state_graph.set_entry_point("preprocess")
        state_graph.add_conditional_edges(
            "preprocess",
            self.proceed_with_research,
            {"Continue": "model", "Finish": "generate_unsafe_response"},
        )
        state_graph.add_edge("model", "postprocess")
        state_graph.add_edge("generate_unsafe_response", "postprocess")
        state_graph.set_finish_point("postprocess")

        self.uncompiled_graph: StateGraph = state_graph

    def _register_userguide_rag(
        self,
        llm: BaseChatModel,
        embedding: Embeddings,
    ) -> None:
        userguide_dir = EmbeddingEnvironment.get_dir("userguide")
        if userguide_dir is None:
            logger.info(
                "User guide embeddings not configured; routing will use reactome only."
            )
            return

        chroma_path = userguide_dir / "sections" / "chroma.sqlite3"
        if not chroma_path.exists():
            logger.warning(
                "User guide embeddings directory exists but Chroma DB is missing at %s",
                chroma_path,
            )
            return

        try:
            self.rags["userguide"] = create_userguide_rag(
                llm, embedding, userguide_dir, streaming=True
            )
            self._available_sources = frozenset(self.rags)
        except (FileNotFoundError, ValueError) as exc:
            logger.warning("User guide RAG unavailable: %s", exc)

    async def preprocess(
        self, state: ReactToMeState, config: RunnableConfig
    ) -> ReactToMeState:
        # Two rounds, not four. This override used to run all four calls back to
        # back, discarding the overlap the base class documents. Only the
        # dependencies force an order: language detection reads the raw
        # `user_input` and so needs nothing from the rephraser, while safety and
        # intent both read `rephrased_input` and so must follow it -- but not
        # each other. Both always run regardless of the safety verdict, here and
        # before, so overlapping them changes no behaviour.
        rephrased_input: str
        detected_language: str
        rephrased_input, detected_language = await asyncio.gather(
            self.rephrase_chain.ainvoke(
                {
                    "user_input": state["user_input"],
                    "chat_history": recent(state.get("chat_history")),
                },
                config,
            ),
            self.language_detector.ainvoke({"user_input": state["user_input"]}, config),
        )
        safety_check: SafetyCheck
        intent: QueryIntent
        safety_check, intent = await asyncio.gather(
            self._check_safety(rephrased_input, config),
            self.intent_classifier.ainvoke(
                {"rephrased_input": rephrased_input}, config
            ),
        )
        active_sources = resolve_active_sources(intent.source, self._available_sources)
        if intent.source not in self._available_sources:
            logger.info(
                "Requested source %r unavailable; falling back to %r",
                intent.source,
                active_sources[0],
            )

        return ReactToMeState(
            rephrased_input=rephrased_input,
            safety=safety_check.safety,
            reason_unsafe=safety_check.reason_unsafe,
            detected_language=detected_language,
            active_sources=active_sources,
        )

    async def _check_safety(
        self, rephrased_input: str, config: RunnableConfig
    ) -> SafetyCheck:
        """The safety verdict -- and a refusal to give one is a "no".

        With json_schema output, a model that refuses to classify a question
        raises OpenAIRefusalError rather than answering "false"; the turn then
        failed outright, and a harmful question got an error instead of the
        polite refusal (review, area 3).
        """
        try:
            result: SafetyCheck = await self.safety_checker.ainvoke(
                {"rephrased_input": rephrased_input}, config
            )
        except OpenAIRefusalError:
            return SafetyCheck(safety="false", reason_unsafe="the request was declined")
        return result

    async def _answer_from_live_services(
        self, state: ReactToMeState, config: RunnableConfig
    ) -> ReactToMeState:
        """Answer from the MCP tools instead of the vector store.

        If the server is unreachable the question falls back to retrieval, with
        a line saying the live lookup failed -- because the alternative is what
        retrieval does unaided with these questions: answer "Reactome primarily
        focuses on Homo sapiens" when Reactome has 96 species. A wrong answer
        delivered confidently is worse than a slow one.
        """
        tools = await get_mcp_tools()
        if not tools:
            # Deliberately NOT reported as an upstream failure, and this is
            # the kind of omission that looks like a bug later.
            #
            # `get_mcp_tools` returns None both when no server is configured
            # and when starting one failed -- and it *remembers* the failure,
            # so every later call returns None too. A retry could therefore
            # never succeed, and marking this transient would buy a second
            # attempt guaranteed to fail. It is a persistent condition, so the
            # sweep should fail loudly on it rather than retry (Principle IV).
            logger.warning(
                "Question routed to live lookup but no MCP tools are available; "
                "falling back to retrieval."
            )
            fallback = dict(state)
            fallback["active_sources"] = ["reactome"]
            # The real config, so the UI still streams the fallback answer.
            return await self.generate_answer(ReactToMeState(**fallback), config)

        report = LiveReport()
        answer = await answer_from_live_services(
            # BaseChatModel satisfies ToolCallingModel at runtime; its
            # bind_tools signature is wider than the Protocol restates.
            cast(ToolCallingModel, self.live_llm),
            tools,
            state["rephrased_input"],
            language=state["detected_language"],
            chat_history=recent(state["chat_history"]) or None,
            config=config,
            report=report,
        )
        return ReactToMeState(
            chat_history=[HumanMessage(state["user_input"]), AIMessage(answer)],
            answer=answer,
            live_tool_failed=report.upstream_failed,
        )

    async def generate_unsafe_response(
        self, state: ReactToMeState, config: RunnableConfig
    ) -> ReactToMeState:
        answer: str = await self.unsafe_answer_generator.ainvoke(
            {
                "language": state["detected_language"],
                "user_input": state["rephrased_input"],
                "reason_unsafe": state["reason_unsafe"],
            },
            config,
        )
        return ReactToMeState(
            chat_history=[
                HumanMessage(state["user_input"]),
                AIMessage(answer),
            ],
            answer=answer,
        )

    async def generate_answer(
        self, state: ReactToMeState, config: RunnableConfig
    ) -> ReactToMeState:
        source = state["active_sources"][0]
        if source == "live":
            return await self._answer_from_live_services(state, config)
        rag = self.rags[source]
        result: dict[str, Any] = await rag.ainvoke(
            {
                "input": state["rephrased_input"],
                # Kept out of `input`: the retriever searches on `input` alone.
                "detected_language": state["detected_language"],
                "chat_history": (
                    recent(state["chat_history"])
                    if state["chat_history"]
                    else [HumanMessage(state["user_input"])]
                ),
            },
            config,
        )
        return ReactToMeState(
            chat_history=[
                HumanMessage(state["user_input"]),
                AIMessage(result["answer"]),
            ],
            answer=result["answer"],
        )


def create_reactome_graph(
    llm: BaseChatModel,
    answer_llm: BaseChatModel,
    embedding: Embeddings,
) -> StateGraph:
    return ReactToMeGraphBuilder(llm, answer_llm, embedding).uncompiled_graph
