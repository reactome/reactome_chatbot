"""The live-data loop's copy of the answer model (react_to_me.live_loop_update).

The loop binds function tools, and OpenAI refuses function tools on
/v1/chat/completions with any reasoning effort but "none". On beta, 3 Dec
2026, the answer model was sent "medium" and every live question failed
with a 400, which the answer sweep caught ("what species are in reactome").
"""

from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from agent.profiles.react_to_me import live_loop_update


def _answer_model(reasoning_effort: str | None) -> ChatOpenAI:
    return ChatOpenAI(
        model="gpt-6-luna",
        reasoning_effort=reasoning_effort,
        api_key=SecretStr("not-used"),
    )


def test_a_reasoning_effort_becomes_none_for_the_tool_loop() -> None:
    answer = _answer_model("medium")
    live = answer.model_copy(update=live_loop_update(answer))
    assert live.reasoning_effort == "none"
    assert live.streaming is True
    # The answer model itself keeps its effort.
    assert answer.reasoning_effort == "medium"


def test_a_model_sent_no_reasoning_effort_is_left_as_it_is() -> None:
    answer = _answer_model(None)
    live = answer.model_copy(update=live_loop_update(answer))
    assert live.reasoning_effort is None
    assert live.streaming is True
