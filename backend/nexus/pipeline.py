"""Moves crawled pages from the store into the index."""

import json
import re
import time
from collections import Counter
from email.utils import parsedate_to_datetime
from pathlib import Path

from .embed import Embedder
from .index import IndexWriter, atomic_write, filter_term
from .pagerank import normalize, pagerank
from .semantic import embed_pages
from .store import Store

_FILE_TYPE = re.compile(r"^file:.*\.(\w{1,5})$")
_COORDINATES = re.compile(r"(-?\d{1,2}\.\d{2,}); (-?\d{1,3}\.\d{2,})(?!\d)")
_SEPARATOR = re.compile(r"\s+[-|\u2013\u2014\u00b7\u00bb]\s+")


def shorten(titles: list[str]) -> list[str]:
    """Drop the site name from the titles of one host.

    "csv - Python documentation" says "Python documentation" on every page: no use to
    a reader, and it dilutes the title match. Only an ending that a third of the site
    shares counts as the site name.
    """

    def split(title: str) -> tuple[str, str]:
        separators = list(_SEPARATOR.finditer(title))
        if not separators:
            return title, ""
        return title[: separators[-1].start()], title[separators[-1].end() :]

    endings = Counter(split(title)[1] for title in titles)
    least = max(3, len(titles) / 3)
    return [
        head if ending and endings[ending] >= least else title
        for title in titles
        for head, ending in [split(title)]
    ]


def tags(page) -> list[str]:
    """Filter terms for lang:, filetype: and after:/before:."""
    found = []
    if language := page["lang"].lower().split("-")[0]:
        found.append(filter_term("lang", language))
    kind = _FILE_TYPE.search(page["url"])
    found.append(filter_term("filetype", kind[1].lower() if kind else "html"))
    try:
        modified = parsedate_to_datetime(page["last_modified"] or "")
        found.append(filter_term("month", f"{modified.year}-{modified.month:02}"))
    except ValueError:
        pass  # the server did not say
    return found


def coordinates(body: str) -> tuple[float, float] | None:
    """Where a place is. Wikipedia prints it as "28.61; 77.23" near the top of the page."""
    if found := _COORDINATES.search(body[:12_000]):
        lat, lon = float(found[1]), float(found[2])
        if abs(lat) <= 90 and abs(lon) <= 180:
            return lat, lon
    return None


def build_index(
    store: Store, directory: Path, *, full: bool = False, embedder: Embedder | None = None
) -> dict:
    """Index new and changed pages. `full` rebuilds while readers keep the old index.

    Anchor text and PageRank depend on *other* pages. PageRank is recomputed every
    time; the anchor text of an unchanged page is refreshed only by a full rebuild.
    """
    started = time.perf_counter()
    store.shorten_titles(shorten)
    # Before the commit, so a reader that sees the new pages also finds their vectors.
    embedded = embed_pages(store, embedder) if embedder else 0
    edges, anchors = store.link_graph()
    removed = store.removed()
    added = 0
    done: list[tuple[int, float]] = []
    places: list[tuple[int, tuple[float, float] | None]] = []
    with IndexWriter(directory) as writer:
        if full:
            writer.clear()
        for page_id in removed:
            writer.delete(page_id)
        for page in store.pages_to_index(full):
            done.append((page["id"], page["fetched_at"]))
            if page["duplicate_of"]:
                writer.delete(page["id"])
                continue
            fields = {
                "title": page["short_title"],
                "headings": page["headings"],
                "anchor": anchors.get(page["id"], ""),
                "url": page["url"].split("://", 1)[1],
                "body": store.get_pages([page["id"]])[page["id"]]["body"],
            }
            writer.add(page["id"], fields, page["host"], tags(page))
            places.append((page["id"], coordinates(fields["body"])))
            added += 1
        # Ranks go first: readers reload when they see the new manifest.
        ranks = normalize(pagerank(store.canonical_ids(), edges))
        atomic_write(directory / "ranks.json", json.dumps(ranks).encode())
        store.save_places(places)
        generation = writer.commit()
    store.mark_indexed(done, removed)
    return {
        "indexed": added,
        "embedded": embedded,
        "removed": len(removed),
        "generation": generation,
        "seconds": round(time.perf_counter() - started, 2),
    }
