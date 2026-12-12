"""The User Guide bundle, built from the guide's MDX source (spec 016, T025).

`make <model>/userguide/Release<N> --guide-dir D --website-commit C` builds it:
the guide's pages in `D`, laid out as the release step copies them from the
website's repository at commit `C` (see `mdx_loader`), embedded into one
Chroma store, `sections`, which `retrievers.userguide` reads. Its manifest
names the release, the model, the commit and the pages, and is written last:
a build that stops halfway leaves `.incomplete`, and is refused by the check.

The reader the chatbot uses does not read this manifest; the release step's
check does (`data_generation.reactome.release_bundle`).
"""

import json
import re
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from chromadb.api.shared_system_client import SharedSystemClient
from langchain_chroma import Chroma

from data_generation.embeddings import build_embeddings
from data_generation.userguide.mdx_loader import UserGuideMDXLoader
from util.bundle_manifest import INCOMPLETE, MANIFEST
from util.embedding_environment import release_from_name

#: The one collection, the directory `retrievers.userguide` opens.
COLLECTION = "sections"

#: Bumped whenever a reader would have to treat the manifest differently.
SCHEMA_VERSION = 1

#: Where the guide's source lives: the release step fetches it from here.
SOURCE_REPOSITORY = "reactome/WebsiteAngular"
SOURCE_FOLDER = "projects/website-angular/content/documentation"

_COMMIT = re.compile(r"[0-9a-f]{40}")


def is_commit(value: str) -> bool:
    """A full commit hash: a branch name would not say which guide was read."""
    return bool(_COMMIT.fullmatch(value))


def build_userguide_bundle(
    bundle_dir: Path,
    guide_dir: Path,
    website_commit: str,
    hf_model: str | None,
    device: str | None = None,
) -> Path:
    """The `sections` store from the guide in `guide_dir`, then the manifest.

    Everything that can be checked is checked before anything is embedded.
    """
    if not is_commit(website_commit):
        raise ValueError(
            f"--website-commit must be the full commit the guide was read at, not "
            f"{website_commit!r}: the manifest records it."
        )
    release = release_from_name(bundle_dir.name)
    if release is None:
        raise ValueError(f"{bundle_dir} is not named Release<N>.")
    loader = UserGuideMDXLoader(guide_dir)
    pages = loader.pages()
    documents = list(loader.documents(pages))
    if not documents:
        raise ValueError(f"The guide in {guide_dir} gave no documents.")

    bundle_dir.mkdir(parents=True, exist_ok=True)
    marker = bundle_dir / INCOMPLETE
    marker.touch()
    manifest_path = bundle_dir / MANIFEST
    manifest_path.unlink(missing_ok=True)

    # Chroma.from_documents adds to whatever is there: a rebuild would hold
    # every section twice.
    persist = bundle_dir / COLLECTION
    if persist.exists():
        shutil.rmtree(persist)
        SharedSystemClient.clear_system_cache()
    store = Chroma.from_documents(
        documents=documents,
        embedding=build_embeddings(hf_model, device, chunk_size=500),
        persist_directory=str(persist),
    )
    stored = store._collection.count()
    SharedSystemClient.clear_system_cache()
    if stored != len(documents):
        raise ValueError(
            f"The {COLLECTION} store holds {stored} documents, and the guide gave "
            f"{len(documents)}."
        )

    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "kind": "userguide",
        "release": release,
        "embedding_model": hf_model,
        "generated": datetime.now(UTC).isoformat(timespec="seconds"),
        "source": {
            "repository": SOURCE_REPOSITORY,
            "folder": SOURCE_FOLDER,
            "commit": website_commit,
            "pages": [str(page.path) for page in pages],
        },
        "collections": {COLLECTION: {"documents": stored}},
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    marker.unlink()
    print(
        f"{stored} sections from {len(pages)} pages of the guide at "
        f"{SOURCE_REPOSITORY}@{website_commit[:12]}."
    )
    return manifest_path
