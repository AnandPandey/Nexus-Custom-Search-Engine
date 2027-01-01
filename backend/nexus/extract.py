"""Turns HTML into the fields the index needs."""

import re
import unicodedata
from dataclasses import dataclass, field
from html import unescape

from bs4 import BeautifulSoup

from .urls import canonicalize

_TOKEN = re.compile(r"<[^>]*>|[^<\s]+")
_HIDDEN = re.compile(r"display\s*:\s*none|visibility\s*:\s*hidden", re.I)

_NOISE = ["script", "style", "noscript", "template", "svg", "nav", "footer", "aside", "iframe"]
_BLOCKS = [
    "p", "div", "section", "article", "li", "ul", "ol", "dl", "dt", "dd", "table", "tr", "td",
    "th", "pre", "blockquote", "h1", "h2", "h3", "h4", "h5", "h6", "br", "hr", "header", "main",
    "figure", "figcaption", "form", "button", "option",
]  # fmt: skip


@dataclass
class Page:
    title: str = ""
    description: str = ""
    headings: str = ""
    text: str = ""
    lang: str = ""
    canonical: str | None = None
    noindex: bool = False
    links: list[tuple[str, str]] = field(default_factory=list)  # url, anchor text


def _clean(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).replace("\u00b6", " ")  # pilcrow permalinks
    return re.sub(r"\s+", " ", text).strip()


def content_block(markup: str) -> str:
    """The main text of a page without semantic tags (Finn, Kushmerick and Smyth, 2001).

    Menus are mostly tags and the article is mostly words. So choose the stretch [i, j]
    with the most tags outside plus words inside. Counting a word as +1 and a tag as -1,
    that is the stretch with the largest sum, which one pass finds.
    """
    tokens = _TOKEN.findall(markup)
    best = total = 0
    start, chosen = 0, (0, 0)
    for i, token in enumerate(tokens):
        total += -1 if token[0] == "<" else 1
        if total <= 0:
            total, start = 0, i + 1
        elif total > best:
            best, chosen = total, (start, i + 1)
    words = [token for token in tokens[slice(*chosen)] if token[0] != "<"]
    return _clean(unescape(" ".join(words)))


def extract(html: bytes | str, url: str, encoding: str | None = None) -> Page:
    if isinstance(html, str):
        encoding = None
    soup = BeautifulSoup(html, "html.parser", from_encoding=encoding)
    page = Page()
    if soup.title:
        page.title = _clean(soup.title.get_text())
    if soup.html:
        page.lang = str(soup.html.get("lang") or "")[:16]

    nofollow = False
    for meta in soup.find_all("meta"):
        name = str(meta.get("name") or "").lower()
        content = str(meta.get("content") or "")
        if name == "description":
            page.description = _clean(content)[:500]
        elif name in ("robots", "nexusbot"):
            directives = content.lower()
            page.noindex |= "noindex" in directives or "none" in directives
            nofollow |= "nofollow" in directives or "none" in directives

    base = url
    if (tag := soup.find("base", href=True)) is not None:
        base = canonicalize(str(tag["href"]), url) or url
    for link in soup.find_all("link", href=True):
        if "canonical" in (link.get("rel") or []):
            page.canonical = canonicalize(str(link["href"]), base)
            break

    # Links come from the whole page; navigation matters for discovery if not for text.
    if not nofollow:
        seen = set()
        for anchor in soup.find_all("a", href=True):
            if "nofollow" in (anchor.get("rel") or []):
                continue
            target = canonicalize(str(anchor["href"]), base)
            if target and target != url and target not in seen:
                seen.add(target)
                page.links.append((target, _clean(anchor.get_text())[:120]))

    # MediaWiki's "[edit]" links and "[12]" footnote marks break up every sentence.
    chrome = soup.find_all(class_=["mw-editsection", "reference", "navbox", "reflist"])
    # Text that visitors cannot see is a classic way to stuff a page with keywords.
    hidden = soup.find_all(style=_HIDDEN) + soup.find_all(hidden=True)
    navigation = soup.find_all(attrs={"role": "navigation"})
    for tag in soup.find_all(_NOISE) + navigation + chrome + hidden:
        if not tag.decomposed:
            tag.decompose()
    for tag in soup.find_all(_BLOCKS):
        # Without this, neighbouring blocks run together: "<li>a</li><li>b</li>" -> "ab".
        tag.insert_before(" ")
        tag.append(" ")
    main = soup.find("main") or soup.find(attrs={"role": "main"}) or soup.find("article")
    if main is None or len(main.get_text()) < 200:
        main = soup.body or soup
    headings = [_clean(tag.get_text()) for tag in main.find_all(["h1", "h2", "h3"])]
    page.headings = " | ".join(heading for heading in headings if heading)
    page.text = _clean(main.get_text())
    if main is soup.body:
        # Nothing marks the main text. Use the guess only if it keeps most of the words.
        block = content_block(str(main))
        if len(block) >= 0.5 * len(page.text):
            page.text = block
    if not page.title:
        page.title = headings[0] if headings else url
    return page
