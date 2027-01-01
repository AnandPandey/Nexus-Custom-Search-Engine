"""Sponsored results: an auction among advertisements that match the query.

Nexus ships without any. To try it, list them in `ads.json` in the data folder:

  [{"title": "...", "text": "...", "url": "https://...", "keywords": ["tea"],
    "bid": 2.5, "ctr": 0.03}]

`bid` is the most the advertiser pays per click and `ctr` how often people click the ad.
"""

import json
from dataclasses import dataclass
from pathlib import Path

from .analysis import tokenize

SLOTS = 2
MIN_RELEVANCE = 0.5


@dataclass(frozen=True)
class Ad:
    title: str
    text: str
    url: str
    keywords: tuple[str, ...]
    bid: float
    ctr: float = 0.02


def load(path: Path) -> list[Ad]:
    if not path.exists():
        return []
    ads = [Ad(**entry) for entry in json.loads(path.read_text(encoding="utf-8"))]
    return [ad for ad in ads if ad.url.startswith(("https://", "http://"))]


def relevance(query: set[str], ad: Ad) -> float:
    """Share of the query that the ad's keywords, title and text cover. Terms are stems."""
    words = " ".join((*ad.keywords, ad.title, ad.text))
    return len(query & {token.term for token in tokenize(words)}) / len(query) if query else 0.0


def auction(query: set[str], ads: list[Ad], slots: int = SLOTS) -> list[tuple[Ad, float]]:
    """The winning ads with their price per click.

    Ranking by bid alone would show irrelevant ads that nobody clicks. Ranking by
    bid x click rate x relevance is ranking by expected income. Each winner pays just
    enough to keep its place above the next one, so bidding one's true value is safe.
    """
    entries = []
    for ad in ads:
        quality = ad.ctr * (match if (match := relevance(query, ad)) >= MIN_RELEVANCE else 0.0)
        if quality > 0 and ad.bid > 0:
            entries.append((ad.bid * quality, quality, ad))
    entries.sort(key=lambda entry: -entry[0])
    following = [score for score, _, _ in entries[1:]] + [0.0]
    return [
        (ad, round(min(ad.bid, below / quality + 0.01), 2))
        for (_, quality, ad), below in zip(entries, following, strict=False)
    ][:slots]
