"""`bin/embeddings_manager`: where bundles are published, and make's Neo4j defaults.

The S3 location moved to `util.embedding_environment` so the release step
(spec 016) and `embeddings_manager` read one constant; the values must not move
with it, or `pull` would look somewhere new for every bundle already published.
"""

import importlib.machinery
import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

import util.embedding_environment as ee

MANAGER = Path(__file__).resolve().parents[2] / "bin" / "embeddings_manager"
BUNDLE = "openai/text-embedding-3-large/reactome/Release99"


def test_the_published_location_is_unchanged() -> None:
    assert ee.S3_BUCKET == "download.reactome.org"
    assert str(ee.S3_PREFIX) == "react-to-me/embeddings"


def _manager() -> ModuleType:
    loader = importlib.machinery.SourceFileLoader("embeddings_manager", str(MANAGER))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


@pytest.mark.requires_retrieval_stack
def test_the_manager_uses_the_shared_location() -> None:
    manager = _manager()
    assert manager.S3_BUCKET is ee.S3_BUCKET
    assert manager.S3_PREFIX is ee.S3_PREFIX


@pytest.mark.requires_retrieval_stack
def test_make_reads_neo4j_from_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """So the release step never puts a password in a command line."""
    monkeypatch.setenv("NEO4J_URI", "bolt://graph:7687")
    monkeypatch.setenv("NEO4J_USERNAME", "reader")
    monkeypatch.setenv("NEO4J_PASSWORD", "not-a-real-one")
    args = _manager().build_parser().parse_args(["make", BUNDLE])
    assert args.neo4j_uri == "bolt://graph:7687"
    assert args.neo4j_username == "reader"
    assert args.neo4j_password == "not-a-real-one"  # noqa: S105


@pytest.mark.requires_retrieval_stack
def test_make_arguments_still_win(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NEO4J_USERNAME", "reader")
    args = (
        _manager()
        .build_parser()
        .parse_args(["make", BUNDLE, "--neo4j-username", "someone-else"])
    )
    assert args.neo4j_username == "someone-else"


@pytest.mark.requires_retrieval_stack
def test_make_defaults_without_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in ("NEO4J_URI", "NEO4J_USERNAME", "NEO4J_PASSWORD"):
        monkeypatch.delenv(name, raising=False)
    args = _manager().build_parser().parse_args(["make", BUNDLE])
    assert args.neo4j_uri == "bolt://localhost:7687"
    assert args.neo4j_username is None
    assert args.neo4j_password is None
