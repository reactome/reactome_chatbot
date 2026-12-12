"""The User Guide bundle: made from the guide's MDX, checked, published (spec 016, T025).

Built from the small guide in `fixtures/userguide/` with fake embeddings, and
checked and published by the release step's own module against a stubbed S3,
as the Reactome bundle is in `test_release_bundle.py`. Nothing calls OpenAI or
S3.
"""

import importlib.machinery
import importlib.util
import io
import json
import shutil
from pathlib import Path
from types import ModuleType
from typing import Any
from zipfile import ZipFile

import pytest
from langchain_core.embeddings import FakeEmbeddings
from test_release_bundle import StubS3, previous_archive

from data_generation.reactome import release_bundle as rb
from data_generation.userguide import bundle as ub
from data_generation.userguide import generate_userguide_embeddings
from data_generation.userguide.mdx_loader import GuideError, UserGuideMDXLoader
from util.bundle_manifest import INCOMPLETE
from util.embedding_environment import S3_BUCKET

pytestmark = pytest.mark.requires_retrieval_stack

MODEL = "openai/text-embedding-3-large"
GUIDE = Path(__file__).parent / "fixtures" / "userguide"
COMMIT = "0123456789abcdef0123456789abcdef01234567"
MANAGER = Path(__file__).resolve().parents[2] / "bin" / "embeddings_manager"


@pytest.fixture(autouse=True)
def _fake_embeddings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ub, "build_embeddings", lambda *a, **k: FakeEmbeddings(size=8))


@pytest.fixture
def archive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(rb, "EM_ARCHIVE", tmp_path)
    return tmp_path


def make(archive: Path, release: int = 99, guide: Path = GUIDE) -> rb.Bundle:
    embedding_id = f"{MODEL}/userguide/Release{release}"
    generate_userguide_embeddings(
        str(archive / embedding_id),
        hf_model=MODEL,
        guide_dir=str(guide),
        website_commit=COMMIT,
    )
    return rb.parse_embedding_id(embedding_id, archive)


def manifest(bundle: rb.Bundle) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((bundle.directory / "manifest.json").read_text())
    return data


def edit_manifest(bundle: rb.Bundle, **changes: Any) -> None:
    data = manifest(bundle)
    data.update(changes)
    (bundle.directory / "manifest.json").write_text(json.dumps(data))


def checked(bundle: rb.Bundle, anonymous: StubS3 | None = None) -> rb.Report:
    return rb.check(bundle, anonymous or StubS3({}), S3_BUCKET)


# --- make ---------------------------------------------------------------------


def test_make_builds_the_sections_and_names_the_commit(archive: Path) -> None:
    bundle = make(archive)
    documents = len(UserGuideMDXLoader(GUIDE).load())
    data = manifest(bundle)
    assert data["release"] == 99
    assert data["embedding_model"] == MODEL
    assert data["kind"] == "userguide"
    assert data["source"] == {
        "repository": "reactome/WebsiteAngular",
        "folder": "projects/website-angular/content/documentation",
        "commit": COMMIT,
        "pages": [
            "userguide.mdx",
            "userguide/analysis/gsa.mdx",
            "userguide/claim-your-work.mdx",
            "userguide/tools.mdx",
        ],
    }
    assert data["collections"] == {"sections": {"documents": documents}}
    assert (bundle.directory / "sections" / "chroma.sqlite3").is_file()
    assert not (bundle.directory / INCOMPLETE).exists()


def test_a_rebuild_replaces_the_store(archive: Path) -> None:
    make(archive)
    bundle = make(archive)
    report = checked(bundle)
    assert report.problems == []
    assert report.collections["sections"]["store"] == len(
        UserGuideMDXLoader(GUIDE).load()
    )


@pytest.mark.parametrize(
    ("guide_dir", "commit", "words"),
    [
        (None, COMMIT, "--guide-dir"),
        (str(GUIDE), None, "--website-commit"),
        (str(GUIDE), "main", "full commit"),
        (str(GUIDE), COMMIT[:12], "full commit"),
    ],
)
def test_make_needs_the_guide_and_its_commit(
    tmp_path: Path, guide_dir: str | None, commit: str | None, words: str
) -> None:
    target = tmp_path / MODEL / "userguide" / "Release99"
    with pytest.raises(ValueError, match=words):
        generate_userguide_embeddings(
            str(target), hf_model=MODEL, guide_dir=guide_dir, website_commit=commit
        )
    assert not target.exists(), "refused before anything is written"


def test_an_empty_guide_is_refused_before_anything_is_written(tmp_path: Path) -> None:
    target = tmp_path / MODEL / "userguide" / "Release99"
    empty = tmp_path / "guide"
    empty.mkdir()
    with pytest.raises(GuideError):
        make(tmp_path, guide=empty)
    assert not target.exists()


def test_a_bundle_not_named_for_a_release_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Release<N>"):
        ub.build_userguide_bundle(tmp_path / "latest", GUIDE, COMMIT, MODEL)


# --- check --------------------------------------------------------------------


def test_a_good_userguide_bundle_passes(archive: Path) -> None:
    report = checked(make(archive))
    assert report.problems == []
    assert any(COMMIT in note for note in report.notes)
    assert any("No Release98 bundle" in note for note in report.notes)


def test_a_manifest_without_the_commit_fails(archive: Path) -> None:
    bundle = make(archive)
    edit_manifest(bundle, source={"repository": "reactome/WebsiteAngular"})
    assert "The manifest names no website commit the guide was built from." in (
        checked(bundle).problems
    )


def test_an_unfinished_userguide_build_fails(archive: Path) -> None:
    bundle = make(archive)
    (bundle.directory / INCOMPLETE).touch()
    assert any("did not finish building" in p for p in checked(bundle).problems)


@pytest.mark.parametrize(
    ("changes", "words"),
    [
        ({"release": 98}, "says release 98"),
        ({"embedding_model": "other/model"}, "says model other/model"),
        ({"collections": {"pages": {"documents": 1}}}, "The manifest lists pages"),
        ({"schema_version": 2}, "not a User Guide manifest"),
        ({"kind": "reactome"}, "not a User Guide manifest"),
        ({"collections": {"sections": {"documents": 1}}}, "its manifest says 1"),
    ],
)
def test_a_wrong_userguide_manifest_fails(
    archive: Path, changes: dict[str, Any], words: str
) -> None:
    bundle = make(archive)
    edit_manifest(bundle, **changes)
    assert any(words in p for p in checked(bundle).problems), checked(bundle).problems


def test_a_userguide_bundle_without_a_manifest_or_store_fails(archive: Path) -> None:
    bundle = make(archive)
    shutil.rmtree(bundle.directory / "sections")
    assert any("holds no store" in p for p in checked(bundle).problems)
    (bundle.directory / "manifest.json").unlink()
    assert any("has no manifest.json" in p for p in checked(bundle).problems)


def test_a_drop_against_the_previous_guide_fails_unless_accepted(
    archive: Path,
) -> None:
    bundle = make(archive)
    previous = StubS3({bundle.previous_key(): previous_archive({"sections": 500})})
    report = checked(bundle, previous)
    assert len(report.problems) == 1
    assert "The sections collection has" in report.problems[0]
    assert "previous release's 500" in report.problems[0]

    known = [name for names in rb.KIND_COLLECTIONS.values() for name in names]
    others = rb.accepted_drop("reactions", "why", "runner", known)
    report = rb.check(bundle, previous, S3_BUCKET, others)
    assert len(report.problems) == 1, "an acceptance covers the collections it names"

    accepted = rb.accepted_drop("sections", "the guide was rewritten", "runner", known)
    report = rb.check(bundle, previous, S3_BUCKET, accepted)
    assert report.problems == []
    assert report.collections["sections"]["accepted"] is True


def test_the_old_userguide_bundle_without_a_manifest_is_noted(archive: Path) -> None:
    bundle = make(archive)
    previous = StubS3({bundle.previous_key(): previous_archive(None, filler=10)})
    report = checked(bundle, previous)
    assert report.problems == []
    assert any("has no manifest" in note for note in report.notes)


# --- main: check and publish ------------------------------------------------


def run_main(
    command: str, archive: Path, objects: dict[str, bytes]
) -> tuple[int, StubS3, dict[str, Any]]:
    signed, anonymous = StubS3(objects), StubS3(objects, 403)
    report = archive / "report.json"
    status = rb.main(
        [command, f"{MODEL}/userguide/Release99", "--report", str(report)],
        clients=lambda: (signed, anonymous),
    )
    return status, signed, json.loads(report.read_text())


def test_publish_uploads_the_userguide_bundle_once(archive: Path) -> None:
    bundle = make(archive)
    objects: dict[str, bytes] = {}
    status, signed, report = run_main("publish", archive, objects)
    assert status == 0, report
    assert signed.puts == [(bundle.key, "*")]
    assert bundle.key.endswith(f"{MODEL}/userguide/Release99")
    with ZipFile(io.BytesIO(objects[bundle.key])) as zipf:
        names = set(zipf.namelist())
    assert {"manifest.json", "sections/chroma.sqlite3"} <= names
    status, _, report = run_main("publish", archive, objects)
    assert status == 1
    assert any("S3 refused to replace it" in p for p in report["problems"])


def test_a_reactome_acceptance_is_valid_for_the_userguide_run(
    archive: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One run, two bundles, one ACCEPT_DROP: a name of either bundle is valid."""
    make(archive)
    monkeypatch.setenv("ACCEPT_DROP", "reactions")
    monkeypatch.setenv("ACCEPT_DROP_REASON", "fewer reactions, checked")
    status, _, report = run_main("check", archive, {})
    assert status == 0, report
    monkeypatch.setenv("ACCEPT_DROP", "proteins")
    signed = StubS3({})
    assert (
        rb.main(["check", f"{MODEL}/userguide/Release99"], lambda: (signed, signed))
        == 2
    )


# --- the command line ---------------------------------------------------------


def _manager() -> ModuleType:
    loader = importlib.machinery.SourceFileLoader("embeddings_manager", str(MANAGER))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


def test_make_takes_the_guide_and_passes_it_to_the_userguide_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = _manager()
    args = manager.build_parser().parse_args(
        [
            "make",
            f"{MODEL}/userguide/Release99",
            "--guide-dir",
            "/app/embeddings/guide",
            "--website-commit",
            COMMIT,
        ]
    )
    assert (args.guide_dir, args.website_commit) == ("/app/embeddings/guide", COMMIT)

    calls: dict[str, dict[str, Any]] = {}
    for name, db in (
        ("generate_userguide_embeddings", "userguide"),
        ("generate_reactome_bundle", "reactome"),
    ):
        monkeypatch.setattr(
            manager, name, lambda *a, _db=db, **k: calls.__setitem__(_db, k)
        )
    monkeypatch.setattr(manager, "use", lambda embedding: None)
    options = vars(args)
    options.pop("func")
    options.pop("embedding")
    for db in ("userguide", "reactome"):
        embedding = manager.EmbeddingSelection(MODEL, db, "Release99")
        manager.make(embedding, **dict(options))
    assert calls["userguide"]["guide_dir"] == "/app/embeddings/guide"
    assert calls["userguide"]["website_commit"] == COMMIT
    assert "guide_dir" not in calls["reactome"]
    assert "website_commit" not in calls["reactome"]
