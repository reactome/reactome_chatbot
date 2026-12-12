"""The User Guide's own source files, as section documents (spec 016, research R11).

The website serves the guide as an application shell, so scraping its pages
yields stylesheets. Its source is MDX in the website's repository, under
`projects/website-angular/content/documentation/`: the guide's index page,
`userguide.mdx`, and one file per page under `userguide/`. The release step
copies those into one folder, keeping that layout, and this reads it:

    <guide>/userguide.mdx                 -> /documentation/userguide
    <guide>/userguide/<page>.mdx          -> /documentation/userguide/<page>
    <guide>/userguide/analysis/gsa.mdx    -> /documentation/userguide/analysis/gsa

Each page's title is its front matter's `title`. The page is split at its
headings of levels 2 to 4 -- the guide uses all three as section headings: the
ReactomeGSA page only level 4, the ORCID tutorial level 3 under a single level
2 -- and each section becomes documents carrying the page title, the section
heading and the section's address on the site, so an answer can link to it.
Images become their alt text, links their text, and HTML is reduced to its text.

A section's address ends in the heading's anchor, made as the website makes it
(`projects/website-angular/src/utils/addAnchorIds.ts`): the heading's text with
whitespace as underscores, unless the page's own table of contents links to the
heading another way (MediaWiki's encoding, or a fragment that only the link's
text matches), and none for a heading whose anchor an earlier heading took.
The heading at the very top of a page is removed by the website
(`stripFirstH`), so what follows it is addressed by the page alone.
"""

import os
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from urllib.parse import quote

import yaml
from langchain_community.document_loaders.base import BaseLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

#: The site the addresses point at. Overridable for a test or another site.
SITE = os.getenv("REACTOME_USERGUIDE_BASE", "https://reactome.org")

#: The guide's place on the site: `<guide>/x.mdx` is served at `/documentation/x`.
SITE_FOLDER = PurePosixPath("/documentation")

#: The guide's index page, which links to every page of the guide.
INDEX = "userguide.mdx"

SPLIT_LEVELS = (2, 3, 4)
MAX_CHUNK_CHARS = 4000
CHUNK_OVERLAP = 200

_FRONT_MATTER = re.compile(r"\A---\n(.*?)\n---\n(.*)\Z", re.S)
_HEADING = re.compile(r"^(#{1,6})(?:[ \t]+(.*?))?[ \t#]*$")
_FENCE = re.compile(r"^\s*(```|~~~)")
_IMAGE = re.compile(r"!\[([^\]]*)\]\((?:<[^>]*>|[^)\s]*)(?:\s+\"[^\"]*\")?\)")
_LINK = re.compile(r"\[([^\]]*)\]\((?:<[^>]*>|[^)\s]*)(?:\s+\"[^\"]*\")?\)")
_LINK_TARGET = re.compile(r"\]\(<?#([^)>\s]+)>?\)|href=\"#([^\"]+)\"")
_LINK_TO_FRAGMENT = re.compile(r"\[([^\]]*)\]\(<?#([^)>\s]+)>?\)")
_GUIDE_LINK = re.compile(r"(?:\]\(<?|href=\")(/documentation/userguide[^)>\"#\s]*)")
_AUTOLINK = re.compile(r"<((?:https?|mailto):[^>\s]+)>")
_IMG_TAG = re.compile(r"<img\b[^>]*?\balt=\"([^\"]*)\"[^>]*>", re.I)
# Scripts, styles, embedded videos, comments, and icons (an icon's text is
# its name, "badge" or "search", not words a reader sees).
_DROPPED_BLOCKS = re.compile(
    r"<(script|style|iframe)\b[^>]*>.*?</\1>|<iframe\b[^>]*/>|<!--.*?-->"
    r"|\{/\*.*?\*/\}|<span\b[^>]*\bclass=\"[^\"]*material-(?:symbols|icons)[^\"]*\"[^>]*>"
    r".*?</span>",
    re.S | re.I,
)
_TAG = re.compile(r"</?[A-Za-z][^>]*>")
_EMPHASIS = re.compile(r"(\*\*|__)(.+?)\1")


class GuideError(ValueError):
    """The guide's folder cannot be read as the guide."""


@dataclass(frozen=True)
class Section:
    heading: str
    level: int
    anchor: str | None
    text: str


@dataclass(frozen=True)
class Page:
    path: PurePosixPath
    title: str
    sections: tuple[Section, ...]

    @property
    def address(self) -> str:
        return f"{SITE}{SITE_FOLDER / self.path.with_suffix('')}"

    def section_address(self, section: Section) -> str:
        if section.anchor is None:
            return self.address
        return f"{self.address}#{quote(section.anchor, safe=_FRAGMENT_SAFE)}"


_FRAGMENT_SAFE = "_-.:~!$&'()*+,;=@/?"


# --- text --------------------------------------------------------------------


def to_text(markdown: str) -> str:
    """Markdown and its HTML as text: images as alt text, links as their text."""
    text = _DROPPED_BLOCKS.sub(" ", markdown)
    text = _IMG_TAG.sub(lambda m: m.group(1), text)
    text = _IMAGE.sub(lambda m: m.group(1), text)
    text = _LINK.sub(lambda m: m.group(1), text)
    text = _AUTOLINK.sub(lambda m: m.group(1).removeprefix("mailto:"), text)
    text = _TAG.sub(" ", text)
    text = _EMPHASIS.sub(lambda m: m.group(2), text)
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    joined = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", joined).strip()


def heading_text(raw: str) -> str:
    """A heading's text, as the rendered page shows it."""
    return re.sub(r"\s+", " ", to_text(raw).replace("`", "")).strip()


# --- anchors, as addAnchorIds.ts makes them ------------------------------------


def mediawiki_anchor(text: str) -> str:
    """Spaces as underscores, other characters percent-encoded with "." for "%"."""
    out = []
    for character in re.sub(r"\s+", "_", text.strip()):
        if re.fullmatch(r"[A-Za-z0-9_\-.:]", character):
            out.append(character)
        else:
            out.extend(f".{byte:02X}" for byte in character.encode("utf-8"))
    return "".join(out)


def _loose(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def anchors(headings: list[str], markdown: str) -> list[str | None]:
    """Each heading's id on the rendered page, None for a heading without one."""
    fragments = {a or b for a, b in _LINK_TARGET.findall(markdown)}
    ids: list[str | None] = [None] * len(headings)
    assigned: set[str] = set()

    # Plain headings whose text names a fragment the page links to.
    for i, text in enumerate(headings):
        if not text:
            continue
        for candidate in (re.sub(r"\s+", "_", text), mediawiki_anchor(text)):
            if candidate in fragments and candidate not in assigned:
                ids[i] = candidate
                assigned.add(candidate)
                break

    # Fragments still naming nothing: matched by the link's text instead.
    unresolved = fragments - assigned
    if unresolved:
        link_text: dict[str, str] = {}
        for text, fragment in _LINK_TO_FRAGMENT.findall(markdown):
            text = re.sub(r"^[\d.\s]+", "", to_text(text)).strip()
            if text and fragment not in link_text:
                link_text[fragment] = text
        wanted: dict[str, str] = {}
        for fragment in sorted(unresolved):
            for key in (fragment.replace("_", " "), link_text.get(fragment)):
                if key:
                    wanted[_loose(key)] = fragment
        for i, text in enumerate(headings):
            if ids[i] is not None or not text:
                continue
            fragment = wanted.get(_loose(text))
            if fragment and fragment not in assigned:
                ids[i] = fragment
                assigned.add(fragment)

    # Every other heading: its text, unless that id is taken.
    for i, text in enumerate(headings):
        if ids[i] is not None or not text:
            continue
        candidate = re.sub(r"\s+", "_", text)
        if candidate not in assigned:
            ids[i] = candidate
            assigned.add(candidate)
    return ids


# --- pages -------------------------------------------------------------------


def read_front_matter(text: str, path: PurePosixPath) -> tuple[dict[str, object], str]:
    match = _FRONT_MATTER.match(text.replace("\r\n", "\n"))
    if match is None:
        raise GuideError(f"{path} has no front matter.")
    try:
        front = yaml.safe_load(match.group(1))
    except yaml.YAMLError as error:
        raise GuideError(f"{path}: its front matter is not YAML: {error}") from error
    if not isinstance(front, dict):
        raise GuideError(f"{path}: its front matter is not a mapping.")
    return front, match.group(2)


def split_sections(body: str) -> tuple[list[str], list[tuple[int, int, list[str]]]]:
    """Every heading's text, and the body split at the headings that start sections.

    Each section is (index of its heading in the list, level, lines); the intro,
    before the first, has index -1 and level 0. Every heading is listed, of any
    level, because each takes its anchor in turn on the website. A heading of
    another level, or one without text, stays inside its section.
    """
    headings: list[str] = []
    blocks: list[tuple[int, int, list[str]]] = [(-1, 0, [])]
    fenced = False
    for line in body.splitlines():
        if _FENCE.match(line):
            fenced = not fenced
        heading = None if fenced else _HEADING.match(line)
        if heading is None:
            blocks[-1][2].append(line)
            continue
        text = heading_text(heading.group(2) or "")
        level = len(heading.group(1))
        headings.append(text)
        if text and level in SPLIT_LEVELS:
            blocks.append((len(headings) - 1, level, []))
        else:
            blocks[-1][2].append(text)
    return headings, blocks


def _top_heading_removed(body: str) -> bool:
    """Whether the page starts with the heading the website removes (stripFirstH)."""
    first = body.lstrip().split("\n", 1)[0]
    match = _HEADING.match(first)
    return match is not None and len(match.group(1)) in (1, 2)


def read_page(text: str, path: PurePosixPath) -> Page:
    front, body = read_front_matter(text, path)
    title = front.get("title")
    if not isinstance(title, str) or not title.strip():
        raise GuideError(f"{path} has no title in its front matter.")
    title = title.strip()
    headings, blocks = split_sections(body)
    ids = anchors(headings, body)
    if (
        len(blocks) > 1
        and blocks[1][0] == 0
        and _top_heading_removed(body)
        and not "\n".join(blocks[0][2]).strip()
    ):
        # The top heading is not on the page: its section is the page's intro.
        blocks[0] = (-1, 0, blocks.pop(1)[2])
    sections = []
    for index, level, lines in blocks:
        heading = headings[index] if index >= 0 else ""
        content = to_text("\n".join(lines)) or heading
        if not content:
            continue
        sections.append(
            Section(
                heading=heading or title,
                level=level,
                anchor=ids[index] if index >= 0 else None,
                text=content,
            )
        )
    return Page(path=path, title=title, sections=tuple(sections))


def _guide_pages(folder: Path) -> list[Path]:
    pages = sorted(folder.glob(INDEX)) + sorted(
        (folder / INDEX.removesuffix(".mdx")).rglob("*.mdx")
    )
    return [page for page in pages if page.is_file()]


def read_guide(folder: Path) -> list[Page]:
    """Every page of the guide in `folder`, checked against the index's links.

    Raises GuideError for an empty folder, a page without a title, or a page the
    index links to that is not there.
    """
    files = _guide_pages(folder)
    if not files:
        raise GuideError(f"{folder} holds no guide pages ({INDEX}, userguide/*.mdx).")
    pages = []
    for file in files:
        relative = PurePosixPath(file.relative_to(folder).as_posix())
        pages.append(read_page(file.read_text(encoding="utf-8"), relative))
    index = folder / INDEX
    if not index.is_file():
        raise GuideError(f"{folder} has no {INDEX}, the guide's index page.")
    present = {str(SITE_FOLDER / page.path.with_suffix("")) for page in pages}
    linked = {
        link.rstrip("/") for link in _GUIDE_LINK.findall(index.read_text("utf-8"))
    }
    missing = sorted(linked - present)
    if missing:
        raise GuideError(
            f"The guide's index links to {', '.join(missing)}, and {folder} has no "
            "page for it."
        )
    return pages


class UserGuideMDXLoader(BaseLoader):
    """The guide's MDX pages as section documents.

    Each document is one section, or a part of a long one, beginning as the
    HTML loader's documents began, so the prompt reads them the same way:

        URL: https://reactome.org/documentation/userguide/claim-your-work#Sign_out_of_ORCID
        Page: Tutorial: How to claim your works
        Section: Sign out of ORCID

        Click Sign out of ORCID, and confirm. ...
    """

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=MAX_CHUNK_CHARS, chunk_overlap=CHUNK_OVERLAP
        )

    def pages(self) -> list[Page]:
        return read_guide(self.folder)

    def load(self) -> list[Document]:
        return list(self.documents(self.pages()))

    def documents(self, pages: Iterable[Page]) -> Iterable[Document]:
        for page in pages:
            for section in page.sections:
                url = page.section_address(section)
                prefix = (
                    f"URL: {url}\nPage: {page.title}\nSection: {section.heading}\n\n"
                )
                for index, chunk in enumerate(self._splitter.split_text(section.text)):
                    yield Document(
                        page_content=prefix + chunk,
                        metadata={
                            "source": url,
                            "page_title": page.title,
                            "section_title": section.heading,
                            "section_level": str(section.level),
                            "chunk_index": str(index),
                        },
                    )
