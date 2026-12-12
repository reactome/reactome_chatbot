"""The release step's checks on a Reactome bundle, and its one-time upload.

Run in the chatbot's image by `deploy/release/embeddings.sh` (spec 016):

    python -m data_generation.reactome.release_bundle absent  <embedding-id>
    python -m data_generation.reactome.release_bundle check   <embedding-id> --report R
    python -m data_generation.reactome.release_bundle publish <embedding-id> --report R
    python -m data_generation.reactome.release_bundle fetch-previous <embedding-id>

`fetch-previous` unpacks the previous release's published bundle of the same
kind into `previous/<model>/<kind>/Release<N-1>` under the embeddings archive,
read anonymously and in ranges straight from S3 (no archive on disk), for the
step's retrieval comparison (research R12). No previous bundle is not an error:
it says so, and writes nothing.

`check` and `publish` take a drop a person has accepted (research R13):
`--accept-drop` names the collections, comma-separated, or `all`, and
`--accept-drop-reason` says why; each defaults to the environment variable of
the same name in capitals (`ACCEPT_DROP`, `ACCEPT_DROP_REASON`), which is how
the release step passes them. Who started the run is `--started-by`, by default
`STARTED_BY` or Jenkins' `BUILD_USER_ID`. An acceptance is refused, before
anything is checked, without a reason or naming a collection the bundle does
not have; it lives only in this run's arguments, so a later run never finds it.

`<embedding-id>` is `<model org>/<model>/<kind>/Release<N>`, as for
`bin/embeddings_manager`, where `<kind>` is `reactome` or `userguide`, and the
bundle is read from that path under the embeddings archive. The User Guide
bundle (spec 016, T025) is checked the same way, against its own manifest:
one collection, `sections`, and the website commit it was built from.

`check` opens the bundle with the readers the chatbot uses -- the manifest
reader, `collection_layouts`, Chroma with `chroma_settings()`, and
`load_keyword_documents` -- rather than with readers of its own, so what passes
here is what the chatbot can load. `publish` runs the same check first, so an
unchecked bundle cannot be published by running `publish` alone, and then writes
the archive only if nothing is at its key: S3 refuses the write otherwise, so a
published bundle is never replaced.
"""

# N803: S3Client's argument names are boto3's (Bucket, Key, ...), not ours.
# ruff: noqa: N803

import argparse
import io
import json
import os
import re
import sys
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import IO, Any, Protocol
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile

import boto3
import chromadb
from botocore import UNSIGNED
from botocore.client import Config
from botocore.exceptions import ClientError
from chromadb.api.shared_system_client import SharedSystemClient
from langchain_chroma import Chroma

from data_generation.reactome.collection_definitions import COLLECTIONS
from data_generation.userguide import bundle as userguide_bundle
from retrievers.csv_chroma import (
    chroma_settings,
    collection_layouts,
    load_keyword_documents,
)
from util.bundle_manifest import INCOMPLETE, MANIFEST, read_manifest
from util.embedding_environment import EM_ARCHIVE, S3_BUCKET, S3_PREFIX

#: A collection with fewer than this share of the previous release's documents
#: fails the check. Reactome grows between releases; a real drop is rare and
#: worth a person's look (spec 016, open question 1).
MINIMUM_SHARE_OF_PREVIOUS = 0.95

#: The most one PutObject carries. The conditional write needs a single
#: request (boto3's managed upload does not pass If-None-Match).
SINGLE_UPLOAD_LIMIT = 5 * 1024**3

_EMBEDDING_ID = re.compile(r"([^/]+/[^/]+)/(reactome|userguide)/(Release(\d+))")

#: Each kind of bundle the step builds, and its collections.
KIND_COLLECTIONS: dict[str, tuple[str, ...]] = {
    "reactome": tuple(collection.name for collection in COLLECTIONS),
    "userguide": (userguide_bundle.COLLECTION,),
}


class S3Client(Protocol):
    """The calls made on a boto3 S3 client: a stub in the tests.

    The argument names are boto3's, which is why they are capitalised (N803 is
    off for this file, at its top).
    """

    def head_object(self, *, Bucket: str, Key: str) -> dict[str, Any]: ...

    def get_object(self, *, Bucket: str, Key: str, Range: str) -> dict[str, Any]: ...

    def put_object(
        self, *, Bucket: str, Key: str, Body: IO[bytes], IfNoneMatch: str
    ) -> dict[str, Any]: ...


@dataclass(frozen=True)
class Bundle:
    """One bundle the step builds: its id, its directory and its S3 key."""

    model: str
    release: int
    directory: Path
    kind: str = "reactome"

    @property
    def embedding_id(self) -> str:
        return f"{self.model}/{self.kind}/Release{self.release}"

    @property
    def key(self) -> str:
        return str(S3_PREFIX / self.embedding_id)

    def previous_key(self) -> str:
        return str(
            S3_PREFIX
            / PurePosixPath(self.model, self.kind, f"Release{self.release - 1}")
        )


def parse_embedding_id(embedding_id: str, archive: Path) -> Bundle:
    match = _EMBEDDING_ID.fullmatch(embedding_id)
    if match is None:
        raise SystemExit(
            f"{embedding_id!r} is not <org>/<model>/<kind>/Release<N> with <kind> "
            f"one of {', '.join(KIND_COLLECTIONS)}: the bundles the release step "
            "builds."
        )
    model, kind, _, release = match.groups()
    return Bundle(
        model=model, release=int(release), directory=archive / embedding_id, kind=kind
    )


@dataclass(frozen=True)
class AcceptedDrop:
    """A drop a person looked at and accepted, for this run only (research R13)."""

    collections: frozenset[str]
    reason: str
    started_by: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "collections": sorted(self.collections),
            "reason": self.reason,
            "started_by": self.started_by,
        }


def accepted_drop(
    collections: str, reason: str, started_by: str, known: Iterable[str]
) -> AcceptedDrop | None:
    """The run's acceptance, None when it accepts nothing.

    Raises ValueError for an acceptance without a reason, a reason with nothing
    accepted (a parameter forgotten), or a collection the bundle does not have.
    """
    names = [name.strip() for name in collections.split(",") if name.strip()]
    reason = reason.strip()
    if not names:
        if reason:
            raise ValueError(
                "A reason for accepting a drop was given, and no collection: set "
                "ACCEPT_DROP to the collections, or clear ACCEPT_DROP_REASON."
            )
        return None
    if not reason:
        raise ValueError(
            f"Accepting a drop in {', '.join(names)} needs a reason: set "
            "ACCEPT_DROP_REASON to what the person who looked at it found."
        )
    known = sorted(known)
    if names == ["all"]:
        chosen = frozenset(known)
    else:
        unknown = sorted(set(names) - set(known))
        if unknown:
            raise ValueError(
                f"ACCEPT_DROP names {', '.join(unknown)}, not a collection of this "
                f"bundle ({', '.join(known)}), or `all`."
            )
        chosen = frozenset(names)
    return AcceptedDrop(
        collections=chosen, reason=reason, started_by=started_by.strip() or "unknown"
    )


@dataclass
class Report:
    """What the check found. Written to the run's folder and archived."""

    bundle: str
    problems: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    collections: dict[str, dict[str, int | bool | None]] = field(default_factory=dict)
    accepted: AcceptedDrop | None = None

    def as_json(self) -> str:
        return json.dumps(
            {
                "bundle": self.bundle,
                "passed": not self.problems,
                "problems": self.problems,
                "notes": self.notes,
                "collections": self.collections,
                "accepted_drop": self.accepted.as_dict() if self.accepted else None,
            },
            indent=2,
        )


# --- the reader's version --------------------------------------------------


def chromadb_problem(version: str) -> str | None:
    """Why this chromadb must not open the bundle, or None.

    chromadb 1.x migrates a bundle's sqlite in place when it opens it: the
    check would change the bundle it is checking, and leave one only 1.x can
    read, while the chatbot is pinned below 1.0.
    """
    major = version.split(".", 1)[0]
    if not major.isdigit() or int(major) >= 1:
        return (
            f"chromadb {version} would migrate the bundle on opening it; the chatbot "
            "reads bundles with chromadb below 1.0 (pyproject.toml)."
        )
    return None


# --- the bundle on disk ----------------------------------------------------


def _check_names(recorded: dict[str, Any], bundle: Bundle, report: Report) -> None:
    """The manifest's release and model are the ones the bundle is named for."""
    if recorded.get("release") != bundle.release:
        report.problems.append(
            f"The manifest says release {recorded.get('release')}, and the bundle is "
            f"named for {bundle.release}."
        )
    if recorded.get("embedding_model") != bundle.model:
        report.problems.append(
            f"The manifest says model {recorded.get('embedding_model')}, and the "
            f"bundle is named for {bundle.model}."
        )


def _count_store(directory: Path) -> int:
    """The documents in a store, opened as the chatbot opens it."""
    try:
        store = Chroma(
            persist_directory=str(directory), client_settings=chroma_settings()
        )
        return store._collection.count()
    finally:
        SharedSystemClient.clear_system_cache()


def check_userguide_bundle(bundle: Bundle, report: Report) -> dict[str, int]:
    """The User Guide bundle's own checks, against its manifest (T025)."""
    directory = bundle.directory
    if (directory / INCOMPLETE).exists():
        report.problems.append(
            f"{directory} did not finish building. Rebuild it before using it."
        )
        return {}
    try:
        recorded = json.loads((directory / MANIFEST).read_text())
    except FileNotFoundError:
        report.problems.append(f"{directory} has no {MANIFEST}.")
        return {}
    except ValueError as error:
        report.problems.append(f"{directory / MANIFEST} is not JSON: {error}")
        return {}
    if not isinstance(recorded, dict):
        report.problems.append(f"{directory / MANIFEST} is not a mapping.")
        return {}
    version = recorded.get("schema_version")
    if (
        version != userguide_bundle.SCHEMA_VERSION
        or recorded.get("kind") != "userguide"
    ):
        report.problems.append(
            f"{directory / MANIFEST} is not a User Guide manifest of schema "
            f"{userguide_bundle.SCHEMA_VERSION} (kind {recorded.get('kind')!r}, "
            f"schema {version!r}). Rebuild the bundle with make."
        )
        return {}
    _check_names(recorded, bundle, report)
    source = recorded.get("source")
    if not isinstance(source, dict):
        source = {}
    commit = source.get("commit")
    if not isinstance(commit, str) or not userguide_bundle.is_commit(commit):
        report.problems.append(
            "The manifest names no website commit the guide was built from."
        )
    else:
        report.notes.append(
            f"Built from {source.get('repository')} at {commit}, "
            f"{len(source.get('pages') or [])} pages."
        )

    name = userguide_bundle.COLLECTION
    collections = recorded.get("collections")
    if not isinstance(collections, dict):
        collections = {}
    listed = sorted(collections)
    if listed != [name]:
        report.problems.append(
            f"The manifest lists {', '.join(listed) or 'nothing'}; the collection "
            f"is {name}."
        )
        return {}
    if not (directory / name / "chroma.sqlite3").is_file():
        report.problems.append(f"{directory / name} holds no store.")
        return {}
    documents = (
        collections[name].get("documents")
        if isinstance(collections[name], dict)
        else None
    )
    stored = _count_store(directory / name)
    report.collections[name] = {"manifest": documents, "store": stored}
    if stored == 0:
        report.problems.append(f"The {name} collection is empty.")
    if stored != documents:
        report.problems.append(
            f"The {name} store holds {stored} documents; its manifest says "
            f"{documents}."
        )
    return {name: stored}


def check_bundle(bundle: Bundle, report: Report) -> dict[str, int]:
    """The bundle's own checks. Returns each collection's documents, as stored."""
    problem = chromadb_problem(chromadb.__version__)
    if problem:
        report.problems.append(problem)
        return {}

    directory = bundle.directory
    if bundle.kind == "userguide":
        if not directory.is_dir():
            report.problems.append(f"{directory} does not exist.")
            return {}
        return check_userguide_bundle(bundle, report)
    if not directory.is_dir():
        report.problems.append(f"{directory} does not exist.")
        return {}
    try:
        manifest = read_manifest(directory)
    except ValueError as error:
        report.problems.append(str(error))
        return {}
    if manifest is None:
        report.problems.append(f"{directory} has no {MANIFEST}.")
        return {}

    recorded = json.loads((directory / MANIFEST).read_text())
    _check_names(recorded, bundle, report)

    expected = [collection.name for collection in COLLECTIONS]
    listed = [collection.name for collection in manifest.collections]
    if sorted(listed) != sorted(expected):
        report.problems.append(
            f"The manifest lists {', '.join(listed) or 'nothing'}; the collections "
            f"are {', '.join(expected)}."
        )
        return {}

    try:
        layouts = collection_layouts(directory)
    except FileNotFoundError as error:
        report.problems.append(str(error))
        return {}

    counts: dict[str, int] = {}
    for name, layout in layouts.items():
        documents = recorded["collections"][name]["documents"]
        stored = _count_store(directory / name)
        try:
            keyword = len(
                load_keyword_documents(
                    directory / "csv_files" / f"{name}.csv", name, layout
                )
            )
        except ValueError as error:
            report.problems.append(str(error))
            keyword = None
        report.collections[name] = {
            "manifest": documents,
            "store": stored,
            "keyword": keyword,
        }
        counts[name] = stored
        if stored == 0:
            report.problems.append(f"The {name} collection is empty.")
        if stored != documents:
            report.problems.append(
                f"The {name} store holds {stored} documents; its manifest says "
                f"{documents}."
            )
        if keyword is not None and keyword != documents:
            report.problems.append(
                f"The {name} keyword index has {keyword} documents; its manifest "
                f"says {documents}."
            )
    return counts


# --- the previous release, read in place -----------------------------------


class RangedObject(io.RawIOBase):
    """An S3 object as a seekable file, read by ranged GETs.

    A zip's directory is at its end, so `ZipFile` reads the manifest of a
    published bundle with a few small requests rather than the whole archive.
    """

    def __init__(self, client: S3Client, bucket: str, key: str) -> None:
        self._client, self._bucket, self._key = client, bucket, key
        self._size = int(client.head_object(Bucket=bucket, Key=key)["ContentLength"])
        self._position = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self._position, io.SEEK_END: self._size}
        self._position = max(0, base[whence] + offset)
        return self._position

    def readinto(self, buffer: Any) -> int:
        view = memoryview(buffer).cast("B")
        if self._position >= self._size or not len(view):
            return 0
        end = min(self._position + len(view), self._size) - 1
        data = self._client.get_object(
            Bucket=self._bucket, Key=self._key, Range=f"bytes={self._position}-{end}"
        )["Body"].read()
        view[: len(data)] = data
        self._position += len(data)
        return len(data)


def previous_counts(
    bundle: Bundle, client: S3Client, bucket: str, report: Report
) -> dict[str, int] | None:
    """Each collection's documents in the previous release's bundle, if it has a manifest.

    None, with a note, when there is no previous bundle to compare with, or it
    predates the manifest: a comparison that cannot be made is reported, and
    does not fail the check.
    """
    key = bundle.previous_key()
    previous = f"Release{bundle.release - 1}"
    try:
        with ZipFile(io.BufferedReader(RangedObject(client, bucket, key))) as archive:
            if MANIFEST not in archive.namelist():
                report.notes.append(
                    f"{previous} has no manifest (an older layout): not compared."
                )
                return None
            data = json.loads(archive.read(MANIFEST))
    except ClientError as error:
        code = error.response.get("Error", {}).get("Code", "?")
        report.notes.append(
            f"No {previous} bundle could be read anonymously ({code}): not compared."
        )
        return None
    except BadZipFile as error:
        report.problems.append(f"The {previous} bundle is not a zip: {error}")
        return None
    return {
        name: int(layout["documents"])
        for name, layout in data.get("collections", {}).items()
    }


def compare_with_previous(
    counts: dict[str, int], previous: dict[str, int], report: Report
) -> None:
    accepted = report.accepted
    for name, documents in counts.items():
        before = previous.get(name)
        report.collections.setdefault(name, {})["previous"] = before
        if before is None:
            report.notes.append(f"The previous bundle has no {name} collection.")
        elif documents < before * MINIMUM_SHARE_OF_PREVIOUS:
            drop = (
                f"The {name} collection has {documents} documents, fewer than "
                f"{MINIMUM_SHARE_OF_PREVIOUS:.0%} of the previous release's {before}"
            )
            if accepted is not None and name in accepted.collections:
                report.collections[name]["accepted"] = True
                report.notes.append(
                    f"{drop}: accepted by {accepted.started_by}, because: "
                    f"{accepted.reason}"
                )
            else:
                report.problems.append(f"{drop}.")


def check(
    bundle: Bundle,
    anonymous: S3Client,
    bucket: str,
    accepted: AcceptedDrop | None = None,
) -> Report:
    """Every check of research R7, with the drops this run accepts passed."""
    report = Report(bundle=bundle.embedding_id, accepted=accepted)
    counts = check_bundle(bundle, report)
    if counts and not report.problems:
        previous = previous_counts(bundle, anonymous, bucket, report)
        if previous is not None:
            compare_with_previous(counts, previous, report)
    return report


# --- S3 --------------------------------------------------------------------


def _status(error: Exception) -> int | None:
    response = getattr(error, "response", None)
    if not isinstance(response, dict):
        return None
    status = response.get("ResponseMetadata", {}).get("HTTPStatusCode")
    return status if isinstance(status, int) else None


def absent(bundle: Bundle, client: S3Client, bucket: str) -> int:
    """0 if nothing is at the bundle's key, 1 if something is, 2 if S3 will not say.

    Without s3:ListBucket, S3 answers a missing key with 403, not 404, so a 403
    cannot be read as "absent".
    """
    try:
        client.head_object(Bucket=bucket, Key=bundle.key)
    except ClientError as error:
        status = _status(error)
        if status == 404:
            print(f"{bundle.embedding_id} is not published yet.")
            return 0
        print(
            f"Cannot tell whether {bundle.embedding_id} is published: S3 answered "
            f"{status}. The server's role needs s3:ListBucket on the embeddings "
            "prefix for a missing key to read as 404 (spec 016, research R5).",
            file=sys.stderr,
        )
        return 2
    print(
        f"{bundle.embedding_id} is already published. Replacing a published bundle "
        "is a person's decision: delete it first, then run the step again.",
        file=sys.stderr,
    )
    return 1


def archive(bundle: Bundle, path: Path) -> int:
    """Zip the bundle as `embeddings_manager push` does: paths relative to it."""
    with ZipFile(path, "w", ZIP_DEFLATED) as zipf:
        for root, _, filenames in os.walk(bundle.directory):
            for filename in sorted(filenames):
                file_path = Path(root) / filename
                zipf.write(file_path, file_path.relative_to(bundle.directory))
    return path.stat().st_size


def publish(
    bundle: Bundle,
    client: S3Client,
    anonymous: S3Client,
    bucket: str,
    report: Report,
) -> bool:
    """Upload the checked bundle once, then read its size back anonymously."""

    path = bundle.directory.with_name(f"{bundle.directory.name}.zip")
    try:
        size = archive(bundle, path)
        if size > SINGLE_UPLOAD_LIMIT:
            report.problems.append(
                f"The archive is {size} bytes, more than one upload carries "
                f"({SINGLE_UPLOAD_LIMIT}). Upload it in parts, with the condition on "
                "the completion (spec 016, research R6)."
            )
            return False
        print(f"Uploading {size} bytes to {bundle.key} ...")
        with open(path, "rb") as body:
            try:
                client.put_object(
                    Bucket=bucket, Key=bundle.key, Body=body, IfNoneMatch="*"
                )
            except ClientError as error:
                if _status(error) in (409, 412):
                    report.problems.append(
                        f"{bundle.embedding_id} was published while this run was "
                        "building; S3 refused to replace it."
                    )
                    return False
                raise
    finally:
        path.unlink(missing_ok=True)

    try:
        head = anonymous.head_object(Bucket=bucket, Key=bundle.key)
    except ClientError as error:
        report.problems.append(
            f"{bundle.embedding_id} was uploaded but cannot be read without "
            f"credentials (S3 answered {_status(error)}), so `pull` will fail."
        )
        return False
    if int(head["ContentLength"]) != size:
        report.problems.append(
            f"{bundle.embedding_id} reads back as {head['ContentLength']} bytes; "
            f"{size} were uploaded."
        )
        return False
    report.notes.append(f"Published {size} bytes at {bundle.key}.")
    return True


# --- the previous release, for the comparison --------------------------------

#: Where `fetch-previous` unpacks, under the embeddings archive.
PREVIOUS = "previous"

#: The size of each ranged read while unpacking a previous bundle.
FETCH_CHUNK = 8 * 1024**2


def previous_bundle_directory(bundle: Bundle, archive: Path) -> Path:
    return (
        archive / PREVIOUS / bundle.model / bundle.kind / f"Release{bundle.release - 1}"
    )


def fetch_previous(
    bundle: Bundle, anonymous: S3Client, bucket: str, archive: Path
) -> Path | None:
    """The previous release's bundle, unpacked; None, said, when there is none."""
    key = bundle.previous_key()
    target = previous_bundle_directory(bundle, archive)
    previous = f"{bundle.model}/{bundle.kind}/Release{bundle.release - 1}"
    try:
        source = RangedObject(anonymous, bucket, key)
    except ClientError as error:
        print(
            f"No {previous} bundle could be read anonymously (S3 answered "
            f"{_status(error)}): nothing to compare with."
        )
        return None
    with ZipFile(io.BufferedReader(source, buffer_size=FETCH_CHUNK)) as zipf:
        for name in zipf.namelist():
            path = (target / name).resolve()
            if not path.is_relative_to(target.resolve()):
                raise ValueError(f"{key} holds {name!r}, outside the bundle.")
        zipf.extractall(target)
    print(f"Unpacked {previous} into {target}.")
    return target


# --- the command line ------------------------------------------------------


def _clients() -> tuple[S3Client, S3Client]:
    """The server's role (the default chain), and an anonymous client."""
    signed: S3Client = boto3.client("s3")
    anonymous: S3Client = boto3.client("s3", config=Config(signature_version=UNSIGNED))
    return signed, anonymous


@contextmanager
def _written(report: Report, path: Path | None) -> Iterator[Report]:
    try:
        yield report
    finally:
        text = report.as_json()
        print(text)
        if path is not None:
            path.write_text(text + "\n")


def main(
    argv: list[str],
    clients: Callable[[], tuple[S3Client, S3Client]] = _clients,
) -> int:
    parser = argparse.ArgumentParser(prog="release_bundle")
    parser.add_argument(
        "command", choices=("absent", "check", "publish", "fetch-previous")
    )
    parser.add_argument("embedding_id")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--accept-drop", default=os.environ.get("ACCEPT_DROP", ""))
    parser.add_argument(
        "--accept-drop-reason", default=os.environ.get("ACCEPT_DROP_REASON", "")
    )
    parser.add_argument(
        "--started-by",
        default=os.environ.get("STARTED_BY") or os.environ.get("BUILD_USER_ID", ""),
    )
    args = parser.parse_args(argv)
    bundle = parse_embedding_id(args.embedding_id, EM_ARCHIVE)
    # Read first, for every command: `absent` runs in the preflight, so an
    # acceptance without a reason stops the run before anything is paid for.
    # One acceptance serves the run's two bundles, so a name is checked
    # against both; each bundle's check uses the names that are its own.
    try:
        accepted = accepted_drop(
            args.accept_drop,
            args.accept_drop_reason,
            args.started_by,
            (name for names in KIND_COLLECTIONS.values() for name in names),
        )
    except ValueError as error:
        print(error, file=sys.stderr)
        return 2
    signed, anonymous = clients()

    if args.command == "absent":
        return absent(bundle, signed, S3_BUCKET)
    if args.command == "fetch-previous":
        fetch_previous(bundle, anonymous, S3_BUCKET, EM_ARCHIVE)
        return 0

    report = check(bundle, anonymous, S3_BUCKET, accepted)
    with _written(report, args.report):
        if report.problems:
            return 1
        if args.command == "publish" and not publish(
            bundle, signed, anonymous, S3_BUCKET, report
        ):
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
