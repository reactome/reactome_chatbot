"""The live-data loop's copy of the answer model (react_to_me.live_loop_model).

The loop binds function tools. gpt-6-luna on /v1/chat/completions refuses them
with any reasoning effort but "none", and on beta, 3 Dec 2026, every live
question failed with that 400. Other models refuse "none" itself (spec 014,
research R1), so the loop switches to "none" only when a tool-bound request at
startup is refused for that reason. These tests script the API's answer.
"""

from typing import Any

import httpx
import openai
import pytest
from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from agent.profiles import react_to_me
from agent.profiles.react_to_me import live_loop_model

LUNA_REFUSAL = (
    "Function tools with reasoning_effort are not supported for gpt-6-luna in "
    "/v1/chat/completions. To use function tools, use /v1/responses or set "
    "reasoning_effort to 'none'."
)


def _bad_request(message: str, param: str | None) -> openai.BadRequestError:
    """In the shape langchain-openai re-raises: "Error code: 400 - {body}"."""
    request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    body = {"error": {"message": message, "param": param}}
    return openai.BadRequestError(
        f"Error code: 400 - {body}",
        response=httpx.Response(400, request=request),
        body=body["error"],
    )


class _Answers:
    """What the probe's request gets back, and how many requests were sent."""

    def __init__(self, error: Exception | None) -> None:
        self.error = error
        self.requests = 0

    def bind_tools(self, tools: Any, **_: Any) -> Any:
        answers = self

        class Bound:
            def invoke(self, _input: Any) -> str:
                answers.requests += 1
                if answers.error is not None:
                    raise answers.error
                return "OK"

        return Bound()


@pytest.fixture
def _mcp_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(react_to_me, "is_configured", lambda: True)


def _answer_model(
    monkeypatch: pytest.MonkeyPatch, effort: str | None, answers: _Answers
) -> ChatOpenAI:
    monkeypatch.setattr(ChatOpenAI, "bind_tools", answers.bind_tools)
    return ChatOpenAI(
        model="gpt-6-luna", reasoning_effort=effort, api_key=SecretStr("not-used")
    )


@pytest.mark.usefixtures("_mcp_configured")
def test_refused_tools_at_its_effort_the_loop_sends_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    answers = _Answers(_bad_request(LUNA_REFUSAL, "reasoning_effort"))
    answer = _answer_model(monkeypatch, "medium", answers)
    live = live_loop_model(answer)
    assert isinstance(live, ChatOpenAI)
    assert live.reasoning_effort == "none"
    assert live.streaming is True
    assert answer.reasoning_effort == "medium"
    assert answers.requests == 1


@pytest.mark.usefixtures("_mcp_configured")
def test_tools_accepted_at_its_effort_the_loop_keeps_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # o3, gpt-6-astra and others refuse "none": they must not be sent it.
    answers = _Answers(None)
    live = live_loop_model(_answer_model(monkeypatch, "low", answers))
    assert isinstance(live, ChatOpenAI)
    assert live.reasoning_effort == "low"
    assert live.streaming is True
    assert answers.requests == 1


@pytest.mark.usefixtures("_mcp_configured")
def test_refused_for_effort_in_other_words_the_loop_sends_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Recognised by the parameter named, should the wording change.
    answers = _Answers(_bad_request("Not supported with tools.", "reasoning_effort"))
    live = live_loop_model(_answer_model(monkeypatch, "medium", answers))
    assert isinstance(live, ChatOpenAI)
    assert live.reasoning_effort == "none"


@pytest.mark.usefixtures("_mcp_configured")
def test_another_refusal_keeps_the_effort_and_starts(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    # Startup goes on: the retrieval answers do not depend on the loop.
    answers = _Answers(_bad_request("Invalid schema for function 'probe'", "tools"))
    live = live_loop_model(_answer_model(monkeypatch, "medium", answers))
    assert isinstance(live, ChatOpenAI)
    assert live.reasoning_effort == "medium"
    assert "Invalid schema for function 'probe'" in caplog.text


@pytest.mark.usefixtures("_mcp_configured")
def test_no_answer_keeps_the_effort(monkeypatch: pytest.MonkeyPatch) -> None:
    request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    answers = _Answers(openai.APIConnectionError(request=request))
    live = live_loop_model(_answer_model(monkeypatch, "medium", answers))
    assert isinstance(live, ChatOpenAI)
    assert live.reasoning_effort == "medium"


def test_no_request_without_the_mcp(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(react_to_me, "is_configured", lambda: False)
    answers = _Answers(_bad_request(LUNA_REFUSAL, "reasoning_effort"))
    live = live_loop_model(_answer_model(monkeypatch, "medium", answers))
    assert isinstance(live, ChatOpenAI)
    assert live.reasoning_effort == "medium"
    assert answers.requests == 0


@pytest.mark.usefixtures("_mcp_configured")
def test_no_request_for_a_model_sent_no_effort(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    answers = _Answers(_bad_request(LUNA_REFUSAL, "reasoning_effort"))
    live = live_loop_model(_answer_model(monkeypatch, None, answers))
    assert isinstance(live, ChatOpenAI)
    assert live.reasoning_effort is None
    assert answers.requests == 0
