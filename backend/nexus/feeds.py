"""Sitemaps and news feeds: lists of pages that a site publishes for programs.

A sitemap names pages a crawler might not find by links, and when they changed. A feed
(RSS or Atom) names the newest pages, and may say how long it stays valid.
"""

import gzip
import io
from dataclasses import dataclass, field
from datetime import datetime
from email.utils import parsedate_to_datetime
from xml.etree import ElementTree

MAX_ENTRIES = 50_000  # the limit in the sitemap standard
DEFAULT_TTL = 60.0  # minutes between visits to a feed that does not say


@dataclass
class Listing:
    pages: list[tuple[str, float | None]] = field(default_factory=list)  # URL, modified
    listings: list[str] = field(default_factory=list)  # further sitemaps
    ttl: float | None = None  # minutes; only feeds have one


def _time(text: str | None) -> float | None:
    """RSS writes dates like e-mail does; sitemaps and Atom use ISO 8601."""
    text = (text or "").strip()
    for read in (datetime.fromisoformat, parsedate_to_datetime):
        try:
            return read(text).timestamp()
        except (ValueError, OverflowError, OSError):
            continue
    return None


def _name(element: ElementTree.Element) -> str:
    return element.tag.rsplit("}", 1)[-1].lower()


def _child(element: ElementTree.Element, *names: str) -> str | None:
    return next((e.text for name in names for e in element if _name(e) == name and e.text), None)


def unpack(data: bytes, limit: int) -> bytes:
    """Sitemaps may be gzip files. Never unpack more than `limit`: they are untrusted."""
    if data[:2] == b"\x1f\x8b":
        with gzip.open(io.BytesIO(data)) as stream:
            data = stream.read(limit + 1)
        if len(data) > limit:
            raise ValueError("too large when unpacked")
    return data


def parse_listing(data: bytes) -> Listing | None:
    """The contents of a sitemap or feed, or None if it is neither."""
    if b"<!DOCTYPE" in data[:2000].upper() or b"<!ENTITY" in data.upper():
        return None  # entities can expand without end, and no real feed needs them
    try:
        root = ElementTree.fromstring(data.strip())
    except ElementTree.ParseError:
        return None
    kind, listing = _name(root), Listing()
    if kind == "sitemapindex":
        listing.listings = [url.strip() for e in root if (url := _child(e, "loc"))]
    elif kind == "urlset":
        for entry in root:
            if url := _child(entry, "loc"):
                listing.pages.append((url.strip(), _time(_child(entry, "lastmod"))))
    elif kind in ("rss", "rdf"):
        listing.ttl = DEFAULT_TTL
        for element in root.iter():
            if _name(element) == "ttl" and (element.text or "").strip().isdigit():
                listing.ttl = max(5.0, float(element.text))
            elif _name(element) == "item" and (url := _child(element, "link")):
                listing.pages.append((url.strip(), _time(_child(element, "pubdate", "date"))))
    elif kind == "feed":
        listing.ttl = DEFAULT_TTL
        for entry in (e for e in root if _name(e) == "entry"):
            links = [e for e in entry if _name(e) == "link" and e.get("href")]
            links.sort(key=lambda e: e.get("rel", "alternate") != "alternate")
            if links:
                modified = _time(_child(entry, "updated", "published"))
                listing.pages.append((links[0].get("href"), modified))
    else:
        return None
    listing.pages = listing.pages[:MAX_ENTRIES]
    listing.listings = listing.listings[:MAX_ENTRIES]
    return listing
