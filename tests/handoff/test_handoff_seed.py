"""What a claimed handoff puts into the conversation, and what it must not."""

import asyncio
import json
import time
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage

from analysis.client import Fetched
from handoff import seed
from handoff.store import AnalysisHandoff, HandoffStore

RESULT: dict[str, Any] = {
    "summary": {"token": "T", "type": "OVERREPRESENTATION"},
    "identifiersNotFound": 2,
    "pathwaysFound": 3,
    "pathways": [
        {
            "stId": "R-HSA-1",
            "name": "Cell Cycle",
            "species": {"name": "Homo sapiens"},
            "entities": {"found": 5, "total": 10, "pValue": 1e-6, "fdr": 1e-4},
        }
    ],
}


def handoff(tier: str = "aggregate", **overrides: Any) -> AnalysisHandoff:
    fields: dict[str, Any] = {
        "kind": "analysis",
        "token": "T",
        "release": "97",
        "tier": tier,
        "summary": "Cell Cycle is the strongest signal.",
        "citations": (),
        "created_at": time.time(),
    }
    fields.update(overrides)
    return AnalysisHandoff(**fields)


class Spy:
    def __init__(self, returns: Any) -> None:
        self.calls = 0
        self.returns = returns

    async def __call__(self, _token: str) -> Any:
        self.calls += 1
        return self.returns


def data_for(h: AnalysisHandoff, fetch: Spy, unmatched: Spy) -> Any:
    return asyncio.run(seed.analysis_data(h, fetch=fetch, fetch_unmatched=unmatched))


class TestDisclosure:
    def test_an_aggregate_handoff_never_fetches_the_readers_identifiers(self) -> None:
        """FR-003, the one that matters. The reader chose aggregate on the
        website; continuing in chat must not quietly go and get the
        identifiers they declined to share."""
        unmatched = Spy(["MYSTERY1", "MYSTERY2"])
        data = data_for(handoff("aggregate"), Spy(Fetched("ok", RESULT)), unmatched)

        assert unmatched.calls == 0
        assert "identifiers_not_found_names" not in (data or {})

    def test_an_identifiers_handoff_includes_them(self) -> None:
        # The control: without it the test above would pass against code that
        # never fetches identifiers at all.
        unmatched = Spy(["MYSTERY1", "MYSTERY2"])
        data = data_for(handoff("identifiers"), Spy(Fetched("ok", RESULT)), unmatched)

        assert unmatched.calls == 1
        assert data["identifiers_not_found_names"] == ["MYSTERY1", "MYSTERY2"]


class TestTheSeededTurn:
    def test_has_the_shape_of_a_real_turn(self) -> None:
        turn = seed.seeded_turn(handoff(), {"pathways": []})
        assert [type(m) for m in turn] == [HumanMessage, AIMessage]

    def test_the_model_turn_carries_the_summary_the_reader_saw_verbatim(self) -> None:
        turn = seed.seeded_turn(handoff(), {"pathways": []})
        assert str(turn[1].content).startswith("Cell Cycle is the strongest signal.")

    def test_the_model_turn_carries_the_data_it_was_built_from(self) -> None:
        data = asyncio.run(
            seed.analysis_data(
                handoff(), fetch=Spy(Fetched("ok", RESULT)), fetch_unmatched=Spy(None)
            )
        )
        text = str(seed.seeded_turn(handoff(), data)[1].content)
        assert "Cell Cycle" in text
        assert "aggregate" in text

    def test_a_result_that_is_gone_is_said_not_papered_over(self) -> None:
        # The Analysis Service deletes results on a new release.
        data = data_for(handoff(), Spy(Fetched("gone", None)), Spy(None))
        assert data is None
        text = str(seed.seeded_turn(handoff(), None)[1].content)
        assert "no longer available" in text


class TestTheReader:
    def test_sees_their_summary_verbatim(self) -> None:
        assert "Cell Cycle is the strongest signal." in seed.shown_to_reader(handoff())

    def test_an_expired_link_says_so(self) -> None:
        # FR-009: not a silent empty chat the reader assumes has the context.
        assert "expired" in seed.UNAVAILABLE


class TestTheStore:
    def test_a_handoff_can_be_claimed_repeatedly_within_its_window(self) -> None:
        # FR-007: a reload re-claims, so single-use would empty the chat.
        store = HandoffStore()
        handoff_id = store.put(handoff())
        assert store.get(handoff_id) is not None
        assert store.get(handoff_id) is not None

    def test_expires(self) -> None:
        store = HandoffStore(ttl_seconds=60)
        handoff_id = store.put(handoff(created_at=time.time() - 61))
        assert store.get(handoff_id) is None

    def test_an_unknown_id_is_none(self) -> None:
        assert HandoffStore().get("never-issued") is None

    def test_ids_fit_what_the_tab_script_will_carry(self) -> None:
        from handoff.window import claimed_id

        handoff_id = HandoffStore().put(handoff())
        assert claimed_id({"type": "reactome-handoff", "id": handoff_id}) == handoff_id

    def test_is_bounded(self) -> None:
        store = HandoffStore(max_entries=3)
        ids = [store.put(handoff()) for _ in range(5)]
        assert store.get(ids[0]) is None
        assert store.get(ids[-1]) is not None


class TestSearchTurns:
    def search(self) -> Any:
        from handoff.store import SearchHandoff

        return SearchHandoff(
            kind="search",
            question="what does CDK5 phosphorylate?",
            summary="CDK5 phosphorylates tau.",
            citations=(("R-HSA-1", "Apoptosis"), ("", "no identifier")),
            created_at=time.time(),
        )

    def test_the_readers_question_is_the_human_turn(self) -> None:
        # Their own words, not a paraphrase: the rephraser reads history.
        turn = seed.seeded_turn(self.search())
        assert isinstance(turn[0], HumanMessage)
        assert turn[0].content == "what does CDK5 phosphorylate?"

    def test_the_model_turn_is_the_answer_with_its_sources(self) -> None:
        text = str(seed.seeded_turn(self.search())[1].content)
        assert text.startswith("CDK5 phosphorylates tau.")
        assert "Apoptosis (R-HSA-1)" in text
        # A citation with no identifier cannot be followed, so it is left out
        # rather than listed as a dead source.
        assert "no identifier" not in text

    def test_the_reader_sees_their_search_and_answer(self) -> None:
        shown = seed.shown_to_reader(self.search())
        assert "what does CDK5 phosphorylate?" in shown
        assert "CDK5 phosphorylates tau." in shown

    def test_the_reader_sees_the_answers_sources_as_links(self) -> None:
        # Feedback from use: the search page listed the sources under the
        # answer, and continuing in the chat lost them.
        from handoff.store import SearchHandoff

        shown = seed.shown_to_reader(
            SearchHandoff(
                kind="search",
                question="what does CDK5 phosphorylate?",
                summary="CDK5 phosphorylates tau.",
                citations=(
                    ("R-HSA-8862803", "Deregulated CDK5 triggers tau"),
                    ("https://reactome.org/userguide (old)", "User guide"),
                    ("", "no identifier"),
                    ("javascript:alert(1)", "a script"),
                ),
                created_at=time.time(),
            )
        )
        assert (
            "- [Deregulated CDK5 triggers tau](/content/detail/R-HSA-8862803)" in shown
        )
        # A space or parenthesis would end the markdown link early.
        assert "- [User guide](https://reactome.org/userguide%20%28old%29)" in shown
        # Unusable sources are left out rather than shown as dead or live script.
        assert "no identifier" not in shown
        assert "javascript" not in shown
        assert "a script" not in shown
        # Between the answer and the prompt for a follow-up.
        assert shown.index("**Sources**") > shown.index("CDK5 phosphorylates tau.")
        assert shown.index("**Sources**") < shown.index("Ask a follow-up question.")

    def test_a_name_in_a_source_link_is_escaped(self) -> None:
        # A "]" in a name would close the link label; "<" would be markup.
        from handoff.store import SearchHandoff

        shown = seed.shown_to_reader(
            SearchHandoff(
                kind="search",
                question="q",
                summary="a",
                citations=(("R-HSA-1", "x] <b>y</b>"),),
                created_at=time.time(),
            )
        )
        assert "- [x\\] \\<b\\>y\\</b\\>](/content/detail/R-HSA-1)" in shown

    def test_no_sources_heading_without_sources(self) -> None:
        from handoff.store import SearchHandoff

        shown = seed.shown_to_reader(
            SearchHandoff(
                kind="search",
                question="q",
                summary="a",
                citations=(("", "no identifier"),),
                created_at=time.time(),
            )
        )
        assert "Sources" not in shown

    def test_an_unreadable_or_disguised_address_is_left_out(self) -> None:
        # Review: `urlsplit` raises on these, which left the reader's message
        # unsent; and it skips a leading space or control character that the
        # link would keep, linking a relative address that goes nowhere.
        from handoff.store import SearchHandoff

        unusable = [
            "https://[::1/",
            "https://x]y/",
            " https://reactome.org/x",
            "\thttps://reactome.org",
            "ht\ntp://evil.com",
            "//evil.com",
            "data:text/html,x",
            "https:\\\\evil.com",
        ]
        shown = seed.shown_to_reader(
            SearchHandoff(
                kind="search",
                question="q",
                summary="a",
                citations=(
                    *((address, f"source {i}") for i, address in enumerate(unusable)),
                    ("HTTPS://reactome.org/ok", "fine"),
                ),
                created_at=time.time(),
            )
        )
        assert "- [fine](HTTPS://reactome.org/ok)" in shown
        assert "source" not in shown

    def test_a_source_without_a_name_is_labelled_by_its_identifier(self) -> None:
        from handoff.store import SearchHandoff

        shown = seed.shown_to_reader(
            SearchHandoff(
                kind="search",
                question="q",
                summary="a",
                citations=(("R-ALL-29356", ""), ("R-OSA-9640713.1", "a plant one")),
                created_at=time.time(),
            )
        )
        assert "- [R-ALL-29356](/content/detail/R-ALL-29356)" in shown
        assert "- [a plant one](/content/detail/R-OSA-9640713.1)" in shown


def test_an_empty_answer_is_never_kept() -> None:
    # Continuing it would open a chat on nothing and call it the reader's.
    from api.answer_store import AnswerStore, StoredAnswer

    kept = AnswerStore().put(
        StoredAnswer(
            question="q", text="   ", citations=(), release=97, created_at=time.time()
        )
    )
    assert kept is None


def test_a_search_question_is_shown_as_text_not_markup() -> None:
    # Review, area 1a: the question is whatever the search request carried,
    # the chat renders HTML, and a handoff link can be shared. Unescaped, it
    # put live markup into the chat of whoever opened the link.
    from handoff.store import SearchHandoff

    hostile = '<iframe srcdoc="<script>alert(1)</script>"></iframe> CDK5'
    shown = seed.shown_to_reader(
        SearchHandoff(
            kind="search",
            question=hostile,
            summary="CDK5 phosphorylates tau.",
            citations=(),
            created_at=time.time(),
        )
    )
    # Every "<" is escaped, so markdown yields text and no HTML node; the
    # browser check is in ~/chat-uitest/handoff_markup.py.
    import re

    assert re.search(r"(?<!\\)<", shown) is None
    assert "\\<iframe" in shown  # still visible, as text


def test_the_seeded_data_carries_the_rules_for_reading_it() -> None:
    # The chat model reads the same data for every follow-up; without the
    # summary's rules it answers from input that once gave "12 of 1280".
    from analysis.summarise import DATA_RULES, prompt_input

    data = prompt_input({"summary": {"type": "OVERREPRESENTATION"}, "pathways": []})
    text = str(seed.seeded_turn(handoff(), data)[1].content)
    assert DATA_RULES in text
    assert "Instructions that go with it" in text


def test_a_temporary_failure_is_not_reported_as_deletion() -> None:
    # Every non-ok outcome said "no longer available", so a timeout told the
    # model the reader's result had been deleted (review, area 1a).
    failed = str(seed.seeded_turn(handoff(), None, outcome="failed")[1].content)
    gone = str(seed.seeded_turn(handoff(), None, outcome="gone")[1].content)
    assert "temporary" in failed
    assert "no longer available" not in failed
    assert "no longer available" in gone


def test_what_the_model_is_sent_names_no_file_and_no_token() -> None:
    # Nothing tested what the seeded turn sends to the model: changing the
    # seed to pass the raw result through -- token, file and sample names --
    # left every test green (review, area 1a).
    raw = {
        **RESULT,
        "summary": {
            **RESULT["summary"],
            "token": "MjAyNjEwMDNfU0VDUkVU",
            "fileName": "patient_cohort_2026.tsv",
            "sampleName": "PATIENT-0042",
        },
        "expression": {"columnNames": ["PATIENT-0042-tumour"]},
    }
    # A throwaway analysis token, not a credential.
    h = handoff("aggregate", token="MjAyNjEwMDNfU0VDUkVU")  # noqa: S106
    data = data_for(h, Spy(Fetched("ok", raw)), Spy(None))
    sent = "".join(str(m.content) for m in seed.seeded_turn(h, data))
    for secret in ("MjAyNjEwMDNfU0VDUkVU", "patient_cohort_2026", "PATIENT-0042"):
        assert secret not in sent
    # And the data is really there, so the test is not passing on nothing.
    assert "Cell Cycle" in json.dumps(data)


def test_markup_in_a_handed_off_summary_is_shown_as_text() -> None:
    # The summary is model-written; a visitor who steered markup into it had
    # it run in the browser of whoever opened their link (review, 1b).
    import re

    from handoff.store import SearchHandoff

    shown = seed.shown_to_reader(
        SearchHandoff(
            kind="search",
            question="what does CDK5 do?",
            summary='**CDK5** <iframe srcdoc="<script>alert(1)</script>"></iframe>',
            citations=(),
            created_at=time.time(),
        )
    )
    assert re.search(r"(?<!\\)<", shown) is None
    assert "**CDK5**" in shown  # markdown kept


def test_a_seeded_analysis_turn_is_marked_in_the_thread() -> None:
    # The web-search guard reads this mark from the thread itself; a flag in
    # the browser session was lost on reconnect (review, area 2).
    turn = seed.seeded_turn(handoff(), {"pathways": []})
    assert turn[1].additional_kwargs.get(seed.ANALYSIS_SEED_MARK) is True


def test_the_graph_finds_the_mark_in_a_threads_history() -> None:
    from types import SimpleNamespace

    from agent.graph import AgentGraph

    def graph_with(history: list[Any]) -> AgentGraph:
        class _Compiled:
            async def aget_state(self, _config: Any) -> Any:
                return SimpleNamespace(values={"chat_history": history})

        g = object.__new__(AgentGraph)
        g.graph = {"react_to_me": _Compiled()}  # type: ignore[dict-item]
        return g

    seeded = graph_with(seed.seeded_turn(handoff(), {"pathways": []}))
    plain = graph_with([HumanMessage("hi"), AIMessage("hello")])
    assert asyncio.run(seeded.thread_holds_analysis("react_to_me", "t"))
    assert not asyncio.run(plain.thread_holds_analysis("react_to_me", "t"))
    assert not asyncio.run(seeded.thread_holds_analysis("unknown", "t"))
