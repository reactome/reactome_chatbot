"""The User Guide's MDX pages as section documents (spec 016, T024, research R11).

Read from a small folder laid out as the release step lays the guide out
(`fixtures/userguide/`): the index page and pages under `userguide/`, one in a
subfolder. The anchors are the website's (`addAnchorIds.ts`), so each case
here is one of its rules.
"""

import shutil
from pathlib import Path, PurePosixPath

import pytest

from data_generation.userguide import mdx_loader as ml

FIXTURE = Path(__file__).parent / "fixtures" / "userguide"
SITE = "https://reactome.org/documentation"

pytestmark = pytest.mark.requires_retrieval_stack


@pytest.fixture
def pages() -> dict[str, ml.Page]:
    return {str(page.path): page for page in ml.read_guide(FIXTURE)}


def addresses(page: ml.Page) -> list[tuple[str, str]]:
    return [(s.heading, page.section_address(s)) for s in page.sections]


# --- pages and addresses ------------------------------------------------------


def test_every_page_is_read_with_its_title_and_address(
    pages: dict[str, ml.Page],
) -> None:
    assert {path: (p.title, p.address) for path, p in pages.items()} == {
        "userguide.mdx": ("User Guide", f"{SITE}/userguide"),
        "userguide/claim-your-work.mdx": (
            "Tutorial: How to claim your works",
            f"{SITE}/userguide/claim-your-work",
        ),
        "userguide/tools.mdx": ("Tools", f"{SITE}/userguide/tools"),
        "userguide/analysis/gsa.mdx": ("ReactomeGSA", f"{SITE}/userguide/analysis/gsa"),
    }


def test_the_top_heading_the_site_removes_is_the_pages_intro(
    pages: dict[str, ml.Page],
) -> None:
    page = pages["userguide/claim-your-work.mdx"]
    assert addresses(page) == [
        ("Tutorial: How to claim your works", f"{SITE}/userguide/claim-your-work"),
        ("Find yourself", f"{SITE}/userguide/claim-your-work#Find_yourself"),
        ("Sign out of ORCID", f"{SITE}/userguide/claim-your-work#Sign_out_of_ORCID"),
    ]
    assert page.sections[0].level == 0
    assert page.sections[0].text.startswith("If you authored pathways")


def test_anchors_follow_the_websites_rules(pages: dict[str, ml.Page]) -> None:
    page = pages["userguide/tools.mdx"]
    base = f"{SITE}/userguide/tools"
    assert addresses(page) == [
        ("Tools", base),
        # The table of contents links in MediaWiki's encoding, by other words.
        ("Gene Set/Mutation Analysis", f"{base}#Gene_Set.2FMutation_Analysis"),
        # A fragment no heading's text makes, matched by the link's own text.
        (
            "Visualization of Structural Variants",
            f"{base}#Structural_Variants_Visualization",
        ),
        # Any other heading: its text, spaces as underscores; level 4 too.
        ("Plotting", f"{base}#Plotting"),
        # The same text again: the id is taken, so the page alone.
        ("Plotting", base),
    ]


def test_level_four_headings_make_sections(pages: dict[str, ml.Page]) -> None:
    page = pages["userguide/analysis/gsa.mdx"]
    assert addresses(page) == [
        (
            "Quantitative analysis",
            f"{SITE}/userguide/analysis/gsa#Quantitative_analysis",
        ),
        (
            "If you use ReactomeGSA, please cite:",
            f"{SITE}/userguide/analysis/gsa#If_you_use_ReactomeGSA,_please_cite:",
        ),
    ]


def test_deeper_empty_and_fenced_headings_stay_in_their_section(
    pages: dict[str, ml.Page],
) -> None:
    last = pages["userguide/tools.mdx"].sections[-1]
    assert "A fifth-level heading stays in its section" in last.text
    assert "Its text belongs to the section above." in last.text
    assert "An image under an empty heading" in last.text
    assert "####" not in last.text
    claim = pages["userguide/claim-your-work.mdx"]
    assert len(claim.sections) == 3
    assert "## not a heading: inside a code block" in claim.sections[-1].text


def test_a_heading_without_a_toc_link_on_the_index(pages: dict[str, ml.Page]) -> None:
    (section,) = pages["userguide.mdx"].sections
    assert pages["userguide.mdx"].section_address(section) == (
        f"{SITE}/userguide#What_is_this_guide_for?"
    )


# --- text --------------------------------------------------------------------


def test_components_are_reduced_to_their_text(pages: dict[str, ml.Page]) -> None:
    index = pages["userguide.mdx"].sections[0].text
    assert "Claim your work" in index
    assert "The tools card" in index, "an image tag as its alt text"
    assert "badge" not in index, "an icon's name is not text"
    assert "<" not in index
    assert "href" not in index
    find, sign_out = pages["userguide/claim-your-work.mdx"].sections[1:]
    assert "\nthe search box\n" in find.text, "an image as its alt text"
    assert "Click your name in the results." in find.text, "a link as its text"
    assert "search_box.gif" not in find.text
    assert "**" not in find.text
    assert "Write to help@example.org for help." in sign_out.text
    gene_sets = pages["userguide/tools.mdx"].sections[1].text
    assert gene_sets == "Paste a gene list."


@pytest.mark.parametrize(
    ("text", "anchor"),
    [
        ("Gene Set/Mutation Analysis", "Gene_Set.2FMutation_Analysis"),
        ("Interaction (FI) Network", "Interaction_.28FI.29_Network"),
        ("Café  au lait", "Caf.C3.A9_au_lait"),
    ],
)
def test_mediawiki_anchors(text: str, anchor: str) -> None:
    assert ml.mediawiki_anchor(text) == anchor


# --- documents ---------------------------------------------------------------


def test_each_section_is_a_document_an_answer_can_link_to() -> None:
    documents = ml.UserGuideMDXLoader(FIXTURE).load()
    by_source = {d.metadata["source"]: d for d in documents}
    document = by_source[f"{SITE}/userguide/claim-your-work#Sign_out_of_ORCID"]
    assert document.page_content.startswith(
        f"URL: {SITE}/userguide/claim-your-work#Sign_out_of_ORCID\n"
        "Page: Tutorial: How to claim your works\n"
        "Section: Sign out of ORCID\n\n"
        "Click Sign out of ORCID"
    )
    assert document.metadata == {
        "source": f"{SITE}/userguide/claim-your-work#Sign_out_of_ORCID",
        "page_title": "Tutorial: How to claim your works",
        "section_title": "Sign out of ORCID",
        "section_level": "3",
        "chunk_index": "0",
    }
    assert len(documents) == sum(
        len(page.sections) for page in ml.read_guide(FIXTURE)
    ), "short sections are one document each"


def test_a_long_section_is_split_with_its_heading_on_each_part(
    tmp_path: Path,
) -> None:
    guide = copy_guide(tmp_path)
    long = "\n\n".join(f"Paragraph {i} " + "word " * 150 for i in range(12))
    (guide / "userguide" / "tools.mdx").write_text(
        "---\ntitle: Tools\n---\n\nAn intro.\n\n## Long\n\n" + long + "\n"
    )
    parts = [
        d
        for d in ml.UserGuideMDXLoader(guide).load()
        if d.metadata["section_title"] == "Long"
    ]
    assert len(parts) > 1
    assert [d.metadata["chunk_index"] for d in parts] == [
        str(i) for i in range(len(parts))
    ]
    for part in parts:
        assert part.page_content.startswith(
            f"URL: {SITE}/userguide/tools#Long\nPage: Tools\nSection: Long\n\n"
        )
        assert len(part.page_content) < ml.MAX_CHUNK_CHARS + 200


# --- a guide that cannot be read ---------------------------------------------


def copy_guide(tmp_path: Path) -> Path:
    guide = tmp_path / "guide"
    shutil.copytree(FIXTURE, guide)
    return guide


def test_an_empty_folder_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ml.GuideError, match="holds no guide pages"):
        ml.read_guide(tmp_path)


def test_a_page_the_index_links_to_must_be_there(tmp_path: Path) -> None:
    guide = copy_guide(tmp_path)
    (guide / "userguide" / "tools.mdx").unlink()
    with pytest.raises(ml.GuideError, match="links to /documentation/userguide/tools"):
        ml.read_guide(guide)


def test_the_index_must_be_there(tmp_path: Path) -> None:
    guide = copy_guide(tmp_path)
    (guide / "userguide.mdx").unlink()
    with pytest.raises(ml.GuideError, match="no userguide.mdx"):
        ml.read_guide(guide)


@pytest.mark.parametrize(
    ("text", "words"),
    [
        ("## No front matter\n\nText.\n", "has no front matter"),
        ("---\ncategory: documentation\n---\n\nText.\n", "has no title"),
        ('---\ntitle: "  "\n---\n\nText.\n', "has no title"),
        ("---\ntitle: [unclosed\n---\n\nText.\n", "not YAML"),
        ("---\n- a list\n---\n\nText.\n", "not a mapping"),
    ],
)
def test_a_page_without_a_title_is_refused(text: str, words: str) -> None:
    with pytest.raises(ml.GuideError, match=words):
        ml.read_page(text, PurePosixPath("userguide/x.mdx"))
