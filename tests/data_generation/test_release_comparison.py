"""The step's retrieval comparison (spec 016, T027, research R12).

`bin/retrieval_baseline compare` with the step's options, on captures written
here; `capture` of a User Guide bundle built with fake embeddings, its
retriever stubbed by the same fake model; and `release_bundle fetch-previous`
against a stubbed S3. Nothing calls OpenAI or S3.
"""

import importlib.machinery
import importlib.util
import io
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any
from zipfile import ZipFile

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import FakeEmbeddings
from test_release_bundle import StubS3

from data_generation.reactome import release_bundle as rb
from data_generation.userguide import bundle as ub
from util.embedding_environment import S3_BUCKET

pytestmark = pytest.mark.requires_retrieval_stack

BASELINE = Path(__file__).resolve().parents[2] / "bin" / "retrieval_baseline"
MODEL = "openai/text-embedding-3-large"
GUIDE = Path(__file__).parent / "fixtures" / "userguide"
COMMIT = "0123456789abcdef0123456789abcdef01234567"


@pytest.fixture(scope="module")
def baseline() -> ModuleType:
    loader = importlib.machinery.SourceFileLoader("retrieval_baseline", str(BASELINE))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


def capture(
    results: dict[str, dict[str, dict[str, list[str]]]], **extra: Any
) -> dict[str, Any]:
    return {"bundle": "b", "k": 10, "layout": "manifest", "results": results, **extra}


BEFORE = capture(
    {
        "q1": {"pathways": {"vector": ["a", "b"], "bm25": ["c"]}},
        "q2": {"pathways": {"vector": ["d", "e"], "bm25": ["f"]}},
    }
)


def run_compare(
    baseline: ModuleType,
    tmp_path: Path,
    before: dict[str, Any],
    after: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    *options: str,
) -> tuple[int, dict[str, Any] | None, str | None]:
    (tmp_path / "before.json").write_text(json.dumps(before))
    (tmp_path / "after.json").write_text(json.dumps(after))
    out, summary = tmp_path / "comparison.json", tmp_path / "summary.txt"
    argv = ["retrieval_baseline", "compare", str(tmp_path / "before.json")]
    argv += [str(tmp_path / "after.json"), *options]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setenv("OPENAI_API_KEY", "not-used-by-compare")
    status = 0
    try:
        baseline.main()
    except SystemExit as exit_:
        status = exit_.code if isinstance(exit_.code, int) else 1
    return (
        status,
        json.loads(out.read_text()) if out.exists() else None,
        summary.read_text() if summary.exists() else None,
    )


def step_options(tmp_path: Path, threshold: str = "0.5") -> list[str]:
    return [
        "--json",
        str(tmp_path / "comparison.json"),
        "--summary",
        str(tmp_path / "summary.txt"),
        "--unstable-above",
        threshold,
    ]


# --- compare -------------------------------------------------------------------


def test_the_same_documents_compare_as_unchanged(
    baseline: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    status, comparison, summary = run_compare(
        baseline, tmp_path, BEFORE, BEFORE, monkeypatch, *step_options(tmp_path)
    )
    assert status == 0
    assert comparison is not None
    assert comparison["comparable"] is True
    assert (comparison["total"], comparison["changed"]) == (4, 0)
    assert comparison["changes"] == []
    assert summary is not None
    assert "0/4 retriever results changed (0%)" in summary


def test_what_was_gained_and_lost_is_listed(
    baseline: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    after = capture(
        {
            "q1": {"pathways": {"vector": ["b", "a"], "bm25": ["c"]}},
            "q2": {"pathways": {"vector": ["d", "x"], "bm25": ["f"]}},
        }
    )
    status, comparison, summary = run_compare(
        baseline, tmp_path, BEFORE, after, monkeypatch, *step_options(tmp_path)
    )
    assert status == 0, "2 of 4 is not more than half"
    assert comparison is not None
    assert comparison["changed"] == 2
    reordered, different = comparison["changes"]
    assert reordered["kind"] == "reordered"
    assert (reordered["question"], reordered["collection"]) == ("q1", "pathways")
    assert different == {
        "question": "q2",
        "collection": "pathways",
        "retriever": "vector",
        "kind": "different documents",
        "before": ["d", "e"],
        "after": ["d", "x"],
        "lost": ["e"],
        "gained": ["x"],
    }
    assert summary is not None
    assert "pathways/vector: 1 with different documents, 1 reordered" in summary


def test_changes_over_the_threshold_exit_3(
    baseline: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    after = capture(
        {
            "q1": {"pathways": {"vector": ["z"], "bm25": ["y"]}},
            "q2": {"pathways": {"vector": ["d", "e"], "bm25": ["w"]}},
        }
    )
    status, comparison, _ = run_compare(
        baseline, tmp_path, BEFORE, after, monkeypatch, *step_options(tmp_path)
    )
    assert comparison is not None
    assert comparison["share_changed"] == 0.75
    assert status == baseline.UNSTABLE == 3
    status, _, _ = run_compare(
        baseline, tmp_path, BEFORE, after, monkeypatch, *step_options(tmp_path, "0.8")
    )
    assert status == 0


def test_captures_that_cannot_be_compared_say_so_and_exit_0(
    baseline: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    older = dict(BEFORE, layout="old")
    status, comparison, summary = run_compare(
        baseline, tmp_path, older, BEFORE, monkeypatch, *step_options(tmp_path)
    )
    assert status == 0
    assert comparison is not None
    assert comparison["comparable"] is False
    assert "different bundle layouts" in comparison["reason"]
    assert summary is not None
    assert summary.startswith("Not compared:")


def test_without_the_step_options_compare_behaves_as_before(
    baseline: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    after = capture({"q1": {"pathways": {"vector": ["z"], "bm25": ["c"]}}, "q2": {}})
    status, comparison, _ = run_compare(baseline, tmp_path, BEFORE, after, monkeypatch)
    assert status == 1, "any change exits 1"
    assert comparison is None
    status, _, _ = run_compare(
        baseline, tmp_path, dict(BEFORE, k=5), BEFORE, monkeypatch
    )
    assert status == 1, "different depths still refuse"


# --- capture of a User Guide bundle ---------------------------------------------


def test_a_userguide_bundle_is_captured_by_its_sections(
    baseline: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeEmbeddings(size=8)
    monkeypatch.setattr(ub, "build_embeddings", lambda *a, **k: fake)
    bundle = tmp_path / MODEL / "userguide" / "Release99"
    ub.build_userguide_bundle(bundle, GUIDE, COMMIT, MODEL)
    monkeypatch.setattr(baseline, "get_embedding", lambda *a, **k: fake)
    questions = tmp_path / "questions.txt"
    questions.write_text("# a comment\nHow do I sign out of ORCID?\n\nWhat is GSA?\n")
    out = tmp_path / "capture.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "retrieval_baseline",
            "capture",
            "--embeddings-dir",
            str(bundle),
            "--questions",
            str(questions),
            "--out",
            str(out),
            "--k",
            "3",
        ],
    )
    monkeypatch.setenv("OPENAI_API_KEY", "fake")
    baseline.main()
    data = json.loads(out.read_text())
    assert data["layout"] == "userguide"
    assert data["collections"] == ["sections"]
    assert set(data["results"]) == {"How do I sign out of ORCID?", "What is GSA?"}
    for per_collection in data["results"].values():
        (ids,) = per_collection["sections"].values()
        assert len(ids) == 3
        assert all(
            i.startswith("https://reactome.org/documentation/userguide") for i in ids
        )


def test_the_userguide_questions_are_where_capture_looks(baseline: ModuleType) -> None:
    questions = baseline.read_questions(baseline.USERGUIDE_QUESTIONS)
    assert len(questions) >= 10
    assert all(q.endswith("?") for q in questions)


@pytest.mark.parametrize(
    ("metadata", "identity"),
    [
        ({"st_id": "R-HSA-1", "url": "u"}, "R-HSA-1"),
        (
            {"source": "https://reactome.org/x#A", "chunk_index": "0"},
            "https://reactome.org/x#A",
        ),
        (
            {"source": "https://reactome.org/x#A", "chunk_index": "2"},
            "https://reactome.org/x#A [2]",
        ),
        ({"source": "csv_files/pathways.csv", "row": 4}, "row:4"),
    ],
)
def test_document_identity(
    baseline: ModuleType, metadata: dict[str, Any], identity: str
) -> None:
    assert baseline.doc_id(Document(page_content="", metadata=metadata)) == identity


# --- fetch-previous ---------------------------------------------------------------


def zipped(files: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    return buffer.getvalue()


def test_the_previous_bundle_is_unpacked_by_ranged_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(rb, "FETCH_CHUNK", 1024)
    bundle = rb.parse_embedding_id(f"{MODEL}/userguide/Release99", tmp_path)
    data = zipped({"manifest.json": b"{}", "sections/chroma.sqlite3": b"x" * 5000})
    anonymous = StubS3({bundle.previous_key(): data})
    target = rb.fetch_previous(bundle, anonymous, S3_BUCKET, tmp_path)
    assert target == tmp_path / "previous" / MODEL / "userguide" / "Release98"
    assert (target / "sections" / "chroma.sqlite3").read_bytes() == b"x" * 5000
    assert len(anonymous.ranges) > 1, "read in ranges, not whole"
    assert not list(tmp_path.glob("**/*.zip")), "no archive written to disk"


@pytest.mark.parametrize("missing", [404, 403])
def test_no_previous_bundle_writes_nothing(
    tmp_path: Path, missing: int, capsys: pytest.CaptureFixture[str]
) -> None:
    bundle = rb.parse_embedding_id(f"{MODEL}/reactome/Release99", tmp_path)
    assert rb.fetch_previous(bundle, StubS3({}, missing), S3_BUCKET, tmp_path) is None
    assert not (tmp_path / "previous").exists()
    assert "nothing to compare with" in capsys.readouterr().out


def test_a_member_outside_the_bundle_is_refused(tmp_path: Path) -> None:
    bundle = rb.parse_embedding_id(f"{MODEL}/reactome/Release99", tmp_path)
    data = zipped({"../../escaped.txt": b"no"})
    with pytest.raises(ValueError, match="outside the bundle"):
        rb.fetch_previous(
            bundle, StubS3({bundle.previous_key(): data}), S3_BUCKET, tmp_path
        )
    assert not (tmp_path.parent / "escaped.txt").exists()


def test_main_fetches_the_previous_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(rb, "EM_ARCHIVE", tmp_path)
    bundle = rb.parse_embedding_id(f"{MODEL}/reactome/Release99", tmp_path)
    anonymous = StubS3({bundle.previous_key(): zipped({"manifest.json": b"{}"})})
    status = rb.main(
        ["fetch-previous", bundle.embedding_id], clients=lambda: (StubS3({}), anonymous)
    )
    assert status == 0
    assert (
        tmp_path / "previous" / MODEL / "reactome" / "Release98" / "manifest.json"
    ).exists()
