"""`GET /api/status`: which embeddings the running chatbot answers from.

Spec 016, T032. The website's release checks call this to confirm that the chat
is up and that it serves the current release's bundles, rather than inferring
it from an answer. Public and read-only, like a health check: it is under the
API prefix, so the human check does not apply, and it needs no caller token,
because it says nothing a reader could not learn from the download site.

One entry per installed bundle::

    {
        "embeddings": {
            "reactome": {"release": 99, "documents": 123456},
            "userguide": {"release": 95, "documents": 789},
        }
    }

- `release` is read from the bundle's directory name (`Release99`), as
  `EmbeddingEnvironment.get_release` reads it; null when the name gives none.
- `documents` is the number of documents in the bundle's vector stores, summed
  over every store in the bundle, counted locally by opening each store as the
  retrievers open it. No embedding function is given, so nothing is embedded
  and no model or other outside service is called.
- A bundle that cannot be counted has `error` in place of `documents`: one of
  `missing` (its directory is gone), `no store` (it holds no vector store) or
  `unreadable` (opening or counting a store failed). One bad bundle does not
  fail the whole answer.

The status code is 200 when the `reactome` bundle is installed and holds
documents, and 503 otherwise -- no bundles at all, no `reactome` bundle, or one
that is missing, unreadable or empty -- because React-to-Me cannot answer from
it. A missing User Guide bundle only shows in its entry: the chat runs without
it.

The bundles are the ones the process read when it started (`app.state`), not
whatever `embeddings/current` names now: the retrievers were built from those,
and a pointer changed under a running process does not change what it serves.
Counts are cached for `CACHE_SECONDS`, and computed on the first call rather
than at startup, so startup costs nothing.

Nothing beyond the release and the count is answered: no path, model or
environment.
"""

import threading
import time
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from langchain_chroma.vectorstores import Chroma

from retrievers.csv_chroma import chroma_settings, list_chroma_subdirectories
from util.embedding_environment import (
    EM_ARCHIVE,
    EmbeddingEnvironment,
    release_from_name,
)
from util.logging import logging

logger = logging.getLogger(__name__)

router = APIRouter()

#: The bundle React-to-Me cannot answer without.
REQUIRED = "reactome"

#: How long a count is reused. Bundles change only when an operator installs one
#: and restarts, so a minute costs nothing and keeps a busy check cheap.
CACHE_SECONDS = 60.0

_cache_lock = threading.Lock()
_cache: tuple[float, tuple[tuple[str, str], ...], dict[str, dict[str, Any]]] | None = (
    None
)


def _count_store(directory: Path) -> int:
    """The documents in one store, opened as the retrievers open it."""
    store = Chroma(persist_directory=str(directory), client_settings=chroma_settings())
    return store._collection.count()


def bundle_status(path: Path) -> dict[str, Any]:
    """One bundle's entry: its release, and its documents or an error."""
    entry: dict[str, Any] = {"release": release_from_name(path.name)}
    directory = EM_ARCHIVE / path
    if not directory.is_dir():
        # Checked first: Chroma creates a directory it is pointed at.
        entry["error"] = "missing"
        return entry
    stores = sorted(list_chroma_subdirectories(directory))
    if not stores:
        entry["error"] = "no store"
        return entry
    try:
        entry["documents"] = sum(_count_store(directory / name) for name in stores)
    except Exception:
        # The reason goes to the log, not the answer: it names server paths.
        logger.exception("Could not count the %s bundle", path.name)
        entry["error"] = "unreadable"
    return entry


def embeddings_status(bundles: dict[str, Path]) -> dict[str, dict[str, Any]]:
    """Every bundle's entry, reused for `CACHE_SECONDS`."""
    global _cache
    key = tuple(sorted((db, str(path)) for db, path in bundles.items()))
    with _cache_lock:
        now = time.monotonic()
        if _cache is not None and _cache[1] == key and now - _cache[0] < CACHE_SECONDS:
            return _cache[2]
        status = {db: bundle_status(path) for db, path in sorted(bundles.items())}
        _cache = (now, key, status)
        return status


def clear_cache() -> None:
    """Forget the cached counts. Tests only."""
    global _cache
    with _cache_lock:
        _cache = None


# A plain `def`: FastAPI runs it in its thread pool, so opening a store never
# holds the event loop the chat shares.
@router.get("/status")
def status(request: Request) -> JSONResponse:
    bundles: dict[str, Path] | None = getattr(request.app.state, "embeddings", None)
    if bundles is None:
        bundles = EmbeddingEnvironment.get_dict()
    entries = embeddings_status(bundles)
    required = entries.get(REQUIRED, {})
    usable = "error" not in required and required.get("documents", 0) > 0
    return JSONResponse(
        {"embeddings": entries},
        status_code=200 if usable else 503,
        headers={"Cache-Control": "no-store"},
    )
