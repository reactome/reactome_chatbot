"""The release step's checks and upload (spec 016, T004-T007).

Real bundles, built by `build_bundle` with fake embeddings, opened by the real
readers: nothing calls OpenAI, Neo4j or S3. S3 is a stub that answers as S3
does -- 404 or 403 for a missing key, 412 for a conditional write onto a taken
one, and byte ranges.
"""

# N803: StubS3 takes boto3's argument names (Bucket, Key, ...), as S3 does.
# ruff: noqa: N803

import csv
import io
import json
import os
import shutil
from pathlib import Path
from typing import IO, Any
from zipfile import ZipFile

import chromadb
import pytest
from botocore.exceptions import ClientError
from chromadb.api.shared_system_client import SharedSystemClient
from langchain_chroma import Chroma
from langchain_core.embeddings import FakeEmbeddings

from data_generation.reactome import bundle_generator
from data_generation.reactome import release_bundle as rb
from data_generation.reactome.collection_definitions import COLLECTIONS, RECORD_TYPE
from retrievers.csv_chroma import chroma_settings
from util.embedding_environment import S3_BUCKET

pytestmark = pytest.mark.requires_retrieval_stack

MODEL = "openai/text-embedding-3-large"
ROWS = 3


def _error(status: int, operation: str) -> ClientError:
    return ClientError(
        {
            "Error": {"Code": str(status), "Message": ""},
            "ResponseMetadata": {"HTTPStatusCode": status},
        },
        operation,
    )


class StubS3:
    """The four calls the step makes, over a dict of objects."""

    def __init__(self, objects: dict[str, bytes], missing: int = 404) -> None:
        self.objects = objects
        # What a missing key answers: 404 with s3:ListBucket, 403 without it.
        self.missing = missing
        self.puts: list[tuple[str, str]] = []
        self.ranges: list[str] = []

    def head_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        assert Bucket == S3_BUCKET
        if Key not in self.objects:
            raise _error(self.missing, "HeadObject")
        return {"ContentLength": len(self.objects[Key])}

    def get_object(self, *, Bucket: str, Key: str, Range: str) -> dict[str, Any]:
        if Key not in self.objects:
            raise _error(self.missing, "GetObject")
        start, end = (int(n) for n in Range.removeprefix("bytes=").split("-"))
        self.ranges.append(Range)
        return {"Body": io.BytesIO(self.objects[Key][start : end + 1])}

    def put_object(
        self, *, Bucket: str, Key: str, Body: IO[bytes], IfNoneMatch: str
    ) -> dict[str, Any]:
        self.puts.append((Key, IfNoneMatch))
        if IfNoneMatch == "*" and Key in self.objects:
            raise _error(412, "PutObject")
        self.objects[Key] = Body.read()
        return {}


@pytest.fixture(autouse=True)
def _fake_embeddings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        bundle_generator, "build_embeddings", lambda *a, **k: FakeEmbeddings(size=8)
    )


def build(archive: Path, release: int = 99, rows: int = ROWS) -> rb.Bundle:
    """A finished bundle of `rows` documents per collection, as `make` leaves it."""
    directory = archive / MODEL / "reactome" / f"Release{release}"
    csv_dir = directory / bundle_generator.CSV_DIR
    csv_dir.mkdir(parents=True)
    for collection in COLLECTIONS:
        with open(csv_dir / f"{collection.name}.csv", "w", newline="") as handle:
            writer = csv.DictWriter(
                handle, fieldnames=list(collection.columns), lineterminator="\n"
            )
            writer.writeheader()
            for i in range(rows):
                writer.writerow(
                    {
                        column: (
                            collection.sources[0].record_type
                            if column == RECORD_TYPE
                            else f"{collection.name} {column} {i}"
                        )
                        for column in collection.columns
                    }
                )
    (csv_dir / bundle_generator.RELEASE_FILE).write_text(
        json.dumps({"release": release})
    )
    bundle_generator.build_bundle(directory, MODEL)
    return rb.parse_embedding_id(f"{MODEL}/reactome/Release{release}", archive)


def edit_manifest(bundle: rb.Bundle, **changes: Any) -> None:
    path = bundle.directory / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest.update(changes)
    path.write_text(json.dumps(manifest))


def previous_archive(documents: dict[str, int] | None, filler: int = 0) -> bytes:
    """A published bundle's zip: a manifest with these counts, or none.

    The manifest goes first and the filler after it, so a reader that fetches
    from the manifest to the end of the object fetches the filler too.
    """
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as archive:
        if documents is not None:
            collections = {n: {"documents": d} for n, d in documents.items()}
            archive.writestr("manifest.json", json.dumps({"collections": collections}))
        if filler:
            archive.writestr("pathways/data.bin", os.urandom(filler))
    return buffer.getvalue()


def checked(bundle: rb.Bundle, anonymous: StubS3 | None = None) -> rb.Report:
    return rb.check(bundle, anonymous or StubS3({}), S3_BUCKET)


# --- check ------------------------------------------------------------------


def test_a_good_bundle_passes(tmp_path: Path) -> None:
    report = checked(build(tmp_path))
    assert report.problems == []
    assert set(report.collections) == {c.name for c in COLLECTIONS}
    for counts in report.collections.values():
        assert counts == {"manifest": ROWS, "store": ROWS, "keyword": ROWS}
    assert any("No Release98 bundle" in note for note in report.notes)


def test_a_missing_collection_fails(tmp_path: Path) -> None:
    bundle = build(tmp_path)
    shutil.rmtree(bundle.directory / "entities")
    assert any("no store for them" in p for p in checked(bundle).problems)


def test_an_empty_collection_fails(tmp_path: Path) -> None:
    bundle = build(tmp_path)
    store = bundle.directory / "reactions"
    shutil.rmtree(store)
    # An empty store, as a build that loaded nothing would leave.
    Chroma(
        persist_directory=str(store),
        client_settings=chroma_settings(),
        embedding_function=FakeEmbeddings(size=8),
    )
    SharedSystemClient.clear_system_cache()
    problems = checked(bundle).problems
    assert "The reactions collection is empty." in problems


def test_a_store_that_disagrees_with_its_manifest_fails(tmp_path: Path) -> None:
    bundle = build(tmp_path)
    manifest = json.loads((bundle.directory / "manifest.json").read_text())
    manifest["collections"]["pathways"]["documents"] = ROWS + 1
    edit_manifest(bundle, collections=manifest["collections"])
    problems = checked(bundle).problems
    assert f"The pathways store holds {ROWS} documents; its manifest says 4." in (
        problems
    )


def test_a_csv_changed_since_the_build_fails(tmp_path: Path) -> None:
    bundle = build(tmp_path)
    with open(bundle.directory / "csv_files" / "pathways.csv", "a") as handle:
        handle.write("a row added after the build\n")
    assert any("has changed since" in p for p in checked(bundle).problems)


def test_an_unfinished_build_fails(tmp_path: Path) -> None:
    bundle = build(tmp_path)
    (bundle.directory / ".incomplete").touch()
    assert any("did not finish building" in p for p in checked(bundle).problems)


def test_a_manifest_for_another_release_fails(tmp_path: Path) -> None:
    bundle = build(tmp_path)
    edit_manifest(bundle, release=98)
    assert any("says release 98" in p for p in checked(bundle).problems)


def test_a_manifest_for_another_model_fails(tmp_path: Path) -> None:
    bundle = build(tmp_path)
    edit_manifest(bundle, embedding_model="other/model")
    assert any("says model other/model" in p for p in checked(bundle).problems)


def test_a_manifest_with_other_collections_fails(tmp_path: Path) -> None:
    bundle = build(tmp_path)
    manifest = json.loads((bundle.directory / "manifest.json").read_text())
    del manifest["collections"]["entities"]
    edit_manifest(bundle, collections=manifest["collections"])
    assert any("The manifest lists" in p for p in checked(bundle).problems)


def test_a_missing_bundle_fails(tmp_path: Path) -> None:
    bundle = rb.parse_embedding_id(f"{MODEL}/reactome/Release99", tmp_path)
    assert checked(bundle).problems == [f"{bundle.directory} does not exist."]


@pytest.mark.parametrize("version", ["1.0.0", "1.3.4", "2.0", "dev"])
def test_a_chromadb_that_would_migrate_the_bundle_is_refused(version: str) -> None:
    assert rb.chromadb_problem(version) is not None


@pytest.mark.parametrize("version", ["0.6.3", "0.5.23"])
def test_the_pinned_chromadb_is_accepted(version: str) -> None:
    assert rb.chromadb_problem(version) is None


def test_the_check_refuses_before_opening_with_chromadb_1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle = build(tmp_path)
    monkeypatch.setattr(chromadb, "__version__", "1.0.0")
    report = checked(bundle)
    assert len(report.problems) == 1
    assert "would migrate" in report.problems[0]
    assert report.collections == {}, "nothing was opened"


def test_only_the_bundles_the_step_builds_are_accepted(tmp_path: Path) -> None:
    bundle = rb.parse_embedding_id(f"{MODEL}/userguide/Release95", tmp_path)
    assert bundle.kind == "userguide"
    assert bundle.key.endswith("/userguide/Release95")
    assert bundle.previous_key().endswith("/userguide/Release94")
    for other in ("uniprot", "alliance", "plantreactome"):
        with pytest.raises(SystemExit):
            rb.parse_embedding_id(f"{MODEL}/{other}/Release95", tmp_path)


# --- against the previous release --------------------------------------------


def test_a_drop_against_the_previous_release_fails(tmp_path: Path) -> None:
    bundle = build(tmp_path)
    previous = {"pathways": ROWS, "reactions": 100, "entities": ROWS}
    anonymous = StubS3({bundle.previous_key(): previous_archive(previous)}, 403)
    report = checked(bundle, anonymous)
    assert report.problems == [
        f"The reactions collection has {ROWS} documents, fewer than 95% of the "
        "previous release's 100."
    ]
    assert report.collections["reactions"]["previous"] == 100


def test_a_small_drop_passes(tmp_path: Path) -> None:
    bundle = build(tmp_path, rows=19)
    # 19 is 95% of 20: on the line, so it passes.
    previous = {c.name: 20 for c in COLLECTIONS}
    anonymous = StubS3({bundle.previous_key(): previous_archive(previous)})
    assert checked(bundle, anonymous).problems == []


def test_the_previous_manifest_is_read_without_the_whole_archive(
    tmp_path: Path,
) -> None:
    bundle = build(tmp_path)
    data = previous_archive({c.name: ROWS for c in COLLECTIONS}, filler=1 << 20)
    anonymous = StubS3({bundle.previous_key(): data})
    assert checked(bundle, anonymous).problems == []
    fetched = sum(
        int(end) - int(start) + 1
        for start, end in (
            r.removeprefix("bytes=").split("-") for r in anonymous.ranges
        )
    )
    assert 0 < fetched < len(data) // 4


def test_a_previous_bundle_without_a_manifest_is_noted(tmp_path: Path) -> None:
    bundle = build(tmp_path)
    anonymous = StubS3({bundle.previous_key(): previous_archive(None, filler=10)})
    report = checked(bundle, anonymous)
    assert report.problems == []
    assert any("has no manifest" in note for note in report.notes)


# --- a drop a person accepted (research R13) -----------------------------------


def dropped(tmp_path: Path) -> tuple[rb.Bundle, StubS3]:
    """A bundle whose reactions fell from 100 to ROWS since the previous release."""
    bundle = build(tmp_path)
    previous = {"pathways": ROWS, "reactions": 100, "entities": ROWS}
    return bundle, StubS3({bundle.previous_key(): previous_archive(previous)})


def accepting(collections: str, reason: str = "fewer orphan reactions") -> Any:
    return rb.accepted_drop(
        collections, reason, "release-runner", (c.name for c in COLLECTIONS)
    )


def test_an_accepted_drop_passes_and_is_recorded(tmp_path: Path) -> None:
    bundle, anonymous = dropped(tmp_path)
    report = rb.check(bundle, anonymous, S3_BUCKET, accepting("reactions"))
    assert report.problems == []
    assert report.collections["reactions"]["accepted"] is True
    assert report.collections["reactions"]["previous"] == 100
    assert report.collections["reactions"]["store"] == ROWS
    (note,) = (n for n in report.notes if "accepted by" in n)
    assert "release-runner" in note
    assert "fewer orphan reactions" in note
    assert "previous release's 100" in note
    recorded = json.loads(report.as_json())["accepted_drop"]
    assert recorded == {
        "collections": ["reactions"],
        "reason": "fewer orphan reactions",
        "started_by": "release-runner",
    }


def test_an_acceptance_covers_only_the_collections_it_names(tmp_path: Path) -> None:
    bundle, anonymous = dropped(tmp_path)
    report = rb.check(bundle, anonymous, S3_BUCKET, accepting("pathways"))
    assert report.problems == [
        f"The reactions collection has {ROWS} documents, fewer than 95% of the "
        "previous release's 100."
    ]
    assert "accepted" not in report.collections["reactions"]


def test_all_accepts_every_collection() -> None:
    accepted = accepting("all")
    assert accepted is not None
    assert accepted.collections == {c.name for c in COLLECTIONS}


def test_no_acceptance_is_none() -> None:
    assert accepting("", reason="") is None


@pytest.mark.parametrize(
    ("collections", "reason", "words"),
    [
        ("reactions", "", "needs a reason"),
        ("reactions", "   ", "needs a reason"),
        ("", "a reason and nothing accepted", "no collection"),
        ("reactions,proteins", "why", "names proteins, not a collection"),
        ("all,reactions", "why", "names all, not a collection"),
    ],
)
def test_a_bad_acceptance_is_refused(collections: str, reason: str, words: str) -> None:
    with pytest.raises(ValueError, match=words):
        accepting(collections, reason)


def test_without_a_starter_the_report_says_unknown() -> None:
    accepted = rb.accepted_drop("reactions", "why", " ", ["reactions"])
    assert accepted is not None
    assert accepted.started_by == "unknown"


# --- absent -------------------------------------------------------------------


def test_absent_reads_404_as_absent(tmp_path: Path) -> None:
    bundle = rb.parse_embedding_id(f"{MODEL}/reactome/Release99", tmp_path)
    assert rb.absent(bundle, StubS3({}, 404), S3_BUCKET) == 0


def test_absent_refuses_a_published_bundle(tmp_path: Path) -> None:
    bundle = rb.parse_embedding_id(f"{MODEL}/reactome/Release99", tmp_path)
    assert rb.absent(bundle, StubS3({bundle.key: b"zip"}), S3_BUCKET) == 1


def test_absent_cannot_tell_from_a_403(tmp_path: Path) -> None:
    bundle = rb.parse_embedding_id(f"{MODEL}/reactome/Release99", tmp_path)
    assert rb.absent(bundle, StubS3({}, 403), S3_BUCKET) == 2


def test_the_key_is_where_pull_looks(tmp_path: Path) -> None:
    bundle = rb.parse_embedding_id(f"{MODEL}/reactome/Release99", tmp_path)
    assert bundle.key == f"react-to-me/embeddings/{MODEL}/reactome/Release99"
    assert bundle.previous_key().endswith("/reactome/Release98")


# --- publish ------------------------------------------------------------------


def run_main(
    command: str, archive: Path, objects: dict[str, bytes], public: bool = True
) -> tuple[int, StubS3, dict[str, Any]]:
    signed = StubS3(objects)
    anonymous = StubS3(objects if public else {}, 403)
    report = archive / "report.json"
    status = rb.main(
        [command, f"{MODEL}/reactome/Release99", "--report", str(report)],
        clients=lambda: (signed, anonymous),
    )
    return status, signed, json.loads(report.read_text())


@pytest.fixture
def archive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(rb, "EM_ARCHIVE", tmp_path)
    return tmp_path


def test_publish_uploads_once_in_pulls_layout(archive: Path) -> None:
    bundle = build(archive)
    objects: dict[str, bytes] = {}
    status, signed, report = run_main("publish", archive, objects)
    assert status == 0, report
    assert signed.puts == [(bundle.key, "*")]
    with ZipFile(io.BytesIO(objects[bundle.key])) as zipf:
        names = set(zipf.namelist())
    assert "manifest.json" in names
    assert "pathways/chroma.sqlite3" in names
    assert "csv_files/pathways.csv" in names
    assert not bundle.directory.with_name("Release99.zip").exists()
    assert report["passed"] is True


def test_publish_refuses_a_bundle_that_fails_its_check(archive: Path) -> None:
    bundle = build(archive)
    (bundle.directory / ".incomplete").touch()
    objects: dict[str, bytes] = {}
    status, signed, report = run_main("publish", archive, objects)
    assert status == 1
    assert signed.puts == []
    assert objects == {}
    assert report["passed"] is False


def test_publish_never_replaces_a_published_bundle(archive: Path) -> None:
    bundle = build(archive)
    objects = {bundle.key: b"published earlier"}
    status, signed, report = run_main("publish", archive, objects)
    assert status == 1
    assert objects[bundle.key] == b"published earlier"
    assert any("S3 refused to replace it" in p for p in report["problems"])
    assert not bundle.directory.with_name("Release99.zip").exists()


def test_publish_fails_when_the_bundle_is_not_public(archive: Path) -> None:
    build(archive)
    status, _, report = run_main("publish", archive, {}, public=False)
    assert status == 1
    assert any("cannot be read without credentials" in p for p in report["problems"])


def test_publish_refuses_an_archive_one_upload_cannot_carry(
    archive: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    build(archive)
    monkeypatch.setattr(rb, "SINGLE_UPLOAD_LIMIT", 10)
    status, signed, report = run_main("publish", archive, {})
    assert status == 1
    assert signed.puts == []
    assert any("more than one upload carries" in p for p in report["problems"])


def test_main_takes_the_acceptance_from_the_environment(
    archive: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """As the release step passes it: by name, ACCEPT_DROP and its reason."""
    bundle = build(archive)
    previous = {"pathways": ROWS, "reactions": 100, "entities": ROWS}
    objects = {bundle.previous_key(): previous_archive(previous)}
    status, _, report = run_main("check", archive, dict(objects))
    assert status == 1, "the drop fails without an acceptance"
    monkeypatch.setenv("ACCEPT_DROP", "reactions")
    monkeypatch.setenv("ACCEPT_DROP_REASON", "checked by hand")
    monkeypatch.setenv("STARTED_BY", "Started by user release-runner")
    status, signed, report = run_main("publish", archive, objects)
    assert status == 0, report
    assert signed.puts == [(bundle.key, "*")]
    assert report["accepted_drop"] == {
        "collections": ["reactions"],
        "reason": "checked by hand",
        "started_by": "Started by user release-runner",
    }


@pytest.mark.parametrize("command", ["absent", "check", "publish"])
def test_main_refuses_an_acceptance_without_a_reason_before_anything(
    archive: Path, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    monkeypatch.setenv("ACCEPT_DROP", "reactions")
    monkeypatch.delenv("ACCEPT_DROP_REASON", raising=False)
    called: list[str] = []

    def clients() -> tuple[StubS3, StubS3]:
        called.append("clients")
        return StubS3({}), StubS3({})

    status = rb.main([command, f"{MODEL}/reactome/Release99"], clients=clients)
    assert status == 2
    assert called == [], "S3 is not asked"


def test_check_alone_uploads_nothing(archive: Path) -> None:
    build(archive)
    status, signed, report = run_main("check", archive, {})
    assert status == 0
    assert signed.puts == []
    assert report["passed"] is True
