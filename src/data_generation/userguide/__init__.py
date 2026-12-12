"""`make` for the User Guide bundle: from the guide's MDX source (spec 016, T025).

The guide used to be fetched as HTML from the site (`fetch.py`,
`html_loader.py`); the new site serves it as an application shell, so it is
read from its source files instead (research R11), and `make` needs the
folder they were copied to and the website commit they came from.
"""

from pathlib import Path

from data_generation.userguide.bundle import build_userguide_bundle


def generate_userguide_embeddings(
    embeddings_dir: str,
    hf_model: str | None = None,
    device: str | None = None,
    guide_dir: str | None = None,
    website_commit: str | None = None,
    **_: object,
) -> Path:
    if not guide_dir or not website_commit:
        raise ValueError(
            "The User Guide bundle is built from the guide's source files: pass "
            "--guide-dir (the guide's pages, as the release step copies them) and "
            "--website-commit (the website commit they came from)."
        )
    return build_userguide_bundle(
        Path(embeddings_dir), Path(guide_dir), website_commit, hf_model, device
    )
