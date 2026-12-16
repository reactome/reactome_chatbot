"""`GET /api/status`: which embeddings the running chatbot answers from (spec 016).

The website's release checks read it to confirm React-to-Me is up and serves the
current release's bundles. Real Chroma stores, built here with fake embeddings,
so the counts are read the way the endpoint reads a real bundle; and every
request is made with the network forbidden, because a status call must never
reach OpenAI or anything else outside the host.
"""

import socket
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from chromadb.api.shared_system_client import SharedSystemClient
from fastapi import FastAPI
from fastapi.testclient import TestClient
from langchain_chroma import Chroma
from langchain_core.embeddings import FakeEmbeddings

from api import status as endpoint
from retrievers.csv_chroma import chroma_settings

pytestmark = pytest.mark.requires_retrieval_stack

PREFIX = "/chat/guest/api"


def store(directory: Path, documents: int) -> None:
    """A Chroma store holding `documents` documents, as a bundle build leaves one."""
    Chroma.from_texts(
        [f"document {n}" for n in range(documents)],
        FakeEmbeddings(size=8),
        persist_directory=str(directory),
        client_settings=chroma_settings(),
    )
    SharedSystemClient.clear_system_cache()


@pytest.fixture
def bundles(tmp_path: Path) -> dict[str, Path]:
    """A reactome bundle of two stores and a User Guide bundle of one."""
    model = tmp_path / "openai" / "text-embedding-3-large"
    reactome = model / "reactome" / "Release99"
    userguide = model / "userguide" / "Release95"
    store(reactome / "reactions", 3)
    store(reactome / "summations", 2)
    store(userguide / "sections", 4)
    return {"reactome": reactome, "userguide": userguide}


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    """Refuse every outgoing connection, and record any attempt.

    TestClient calls the app in-process, so a request needs no socket; any
    connection is the endpoint (or a store it opens) reaching outside.
    """
    attempts: list[str] = []

    def refuse(*args: object, **_kwargs: object) -> Any:
        attempts.append(repr(args[:2]))
        raise OSError("network is forbidden in this test")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    # And no key to spend, should anything construct an OpenAI client.
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    endpoint.clear_cache()
    yield attempts
    endpoint.clear_cache()
    SharedSystemClient.clear_system_cache()


def get(installed: dict[str, Path]) -> tuple[int, dict[str, Any], str]:
    app = FastAPI()
    app.include_router(endpoint.router, prefix=PREFIX)
    app.state.embeddings = installed
    response = TestClient(app).get(f"{PREFIX}/status")
    return (
        response.status_code,
        response.json(),
        response.headers.get("cache-control", ""),
    )


def test_two_bundles_are_reported(bundles: dict[str, Path]) -> None:
    code, body, cache = get(bundles)
    assert code == 200
    assert body == {
        "embeddings": {
            "reactome": {"release": 99, "documents": 5},
            "userguide": {"release": 95, "documents": 4},
        }
    }
    assert cache == "no-store"


def test_a_missing_bundle_is_an_entry_not_a_failure(
    bundles: dict[str, Path], tmp_path: Path
) -> None:
    # Installed in embeddings/current, gone from disk: a stale pointer.
    bundles["userguide"] = tmp_path / "gone" / "userguide" / "Release96"
    code, body, _ = get(bundles)
    assert code == 200
    assert body["embeddings"]["reactome"] == {"release": 99, "documents": 5}
    assert body["embeddings"]["userguide"] == {"release": 96, "error": "missing"}
    # And looking did not create it, as Chroma would have.
    assert not bundles["userguide"].exists()


def test_a_missing_reactome_bundle_is_503(
    bundles: dict[str, Path], tmp_path: Path
) -> None:
    bundles["reactome"] = tmp_path / "gone" / "reactome" / "Release99"
    code, body, _ = get(bundles)
    assert code == 503
    assert body["embeddings"]["reactome"] == {"release": 99, "error": "missing"}
    assert body["embeddings"]["userguide"] == {"release": 95, "documents": 4}


def test_a_bundle_with_no_store_is_reported(tmp_path: Path) -> None:
    empty = tmp_path / "reactome" / "Release99"
    empty.mkdir(parents=True)
    code, body, _ = get({"reactome": empty})
    assert code == 503
    assert body == {"embeddings": {"reactome": {"release": 99, "error": "no store"}}}


def test_an_unreadable_store_is_reported_without_its_path(tmp_path: Path) -> None:
    broken = tmp_path / "reactome" / "Release99"
    (broken / "reactions").mkdir(parents=True)
    (broken / "reactions" / "chroma.sqlite3").write_text("not a database")
    code, body, _ = get({"reactome": broken})
    assert code == 503
    assert body == {"embeddings": {"reactome": {"release": 99, "error": "unreadable"}}}


def test_no_bundle_at_all_is_503() -> None:
    code, body, _ = get({})
    assert code == 503
    assert body == {"embeddings": {}}


def test_a_name_without_a_release_gives_null(tmp_path: Path) -> None:
    unnamed = tmp_path / "reactome" / "latest"
    store(unnamed / "reactions", 1)
    code, body, _ = get({"reactome": unnamed})
    assert code == 200
    assert body == {"embeddings": {"reactome": {"release": None, "documents": 1}}}


def test_no_network_or_model_call_is_made(
    bundles: dict[str, Path], no_network: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # The network is refused by the fixture; this records the attempts, so a
    # call that was caught and swallowed on the way still fails the test. And
    # an embedding of any kind is refused outright.
    def no_embedding(*_args: object, **_kwargs: object) -> Any:
        raise AssertionError("the status endpoint embedded something")

    monkeypatch.setattr(FakeEmbeddings, "embed_query", no_embedding)
    monkeypatch.setattr(FakeEmbeddings, "embed_documents", no_embedding)
    code, _, _ = get(bundles)
    assert code == 200
    assert no_network == []


def test_counts_are_cached(bundles: dict[str, Path]) -> None:
    get(bundles)
    store(bundles["reactome"] / "entities", 7)
    _, body, _ = get(bundles)
    assert body["embeddings"]["reactome"]["documents"] == 5
    endpoint.clear_cache()
    _, body, _ = get(bundles)
    assert body["embeddings"]["reactome"]["documents"] == 12
