"""python -m nexus lab <experiment>: prints what the experiments find in the collection."""

import random
from collections.abc import Callable
from pathlib import Path

from ..index import Snapshot
from ..segment import PostingsReader
from ..stemmer import stem
from ..store import Store
from . import codecs
from .associations import MEASURES, Cooccurrence, refine, stem_classes
from .krovetz import krovetz
from .mapreduce import index_mapper, index_reducer, map_reduce
from .textstats import ResultEstimates, TextStatistics

SAMPLE = 3000  # pages; enough for stable numbers in a few seconds
PASSAGE = 100  # words


def _pages(data: Path, count: int = SAMPLE) -> list[tuple[int, str]]:
    """A random sample, the same one every time."""
    store = Store(data / "nexus.db")
    ids = sorted(i for i, _ in store.titles())
    chosen = random.Random(1).sample(ids, min(count, len(ids)))
    pages = store.get_pages(chosen)
    return [(i, pages[i]["body"]) for i in chosen if i in pages]


def text(data: Path, words: list[str]) -> str:
    """Zipf's law, Heaps' law and frequent phrases"""
    statistics = TextStatistics(body for _, body in _pages(data))
    lines = [f"{statistics.total:,} words, {len(statistics.words):,} different", ""]
    lines += [
        "Zipf's law: rank x probability stays near 0.1",
        "   rank word            count  r x P",
    ]
    lines += [f"{r:7,} {w:<12} {c:>8,}  {p:.3f}" for r, w, c, p in statistics.zipf()]
    lines += ["", "words that occur n times: share of the vocabulary, and Zipf's prediction"]
    lines += [f"  {n}  {a:.3f}  {b:.3f}" for n, a, b in statistics.frequency_of_frequencies()]
    k, beta = statistics.heaps()
    lines += ["", f"Heaps' law: vocabulary = {k:.1f} x words^{beta:.2f}"]
    lines += ["", "frequent phrases: " + ", ".join(p for p, _ in statistics.phrases(15))]
    return "\n".join(lines)


def associations(data: Path, words: list[str]) -> str:
    """words that belong to the given word, by four measures"""
    bodies = [body for _, body in _pages(data)]
    lines = []
    for label, size in (("on the same page", None), ("within five words", 5)):
        counts = Cooccurrence(bodies, words[0], size)
        lines.append(f"{label}:")
        for measure in MEASURES:
            found = ", ".join(word for word, _ in counts.strongest(measure))
            lines.append(f"  {measure:<12} {found or '(too rare in the sample)'}")
    return "\n".join(lines)


def estimate(data: Path, words: list[str]) -> str:
    """how many pages have all the given words, by several estimates"""
    estimates = ResultEstimates(Snapshot(data / "index"))
    lines = [
        f"actual                   {estimates.actual(words):,}",
        f"words independent        {estimates.independent(words):,.0f}",
    ]
    if len(words) == 3:
        lines.append(f"from pairs of words      {estimates.from_pairs(*words):,.0f}")
    lines.append(f"from a sample            {estimates.from_sample(words):,.0f}")
    if len(words) == 2:
        size = estimates.collection_size(*words)
        lines.append(f"collection size from it  {size:,.0f} (really {estimates.total:,})")
    return "\n".join(lines)


def compression(data: Path, words: list[str]) -> str:
    """bits per number of each integer code, on the real index"""
    snapshot = Snapshot(data / "index")
    gaps: list[int] = []
    for segment in snapshot.segments:
        for word in words or ["the", "india", "python", "energy", "king", "river"]:
            if info := segment.lookup(stem(word.lower())):
                docs = [doc + 1 for doc in PostingsReader(segment, info).docs()]
                gaps += codecs.gaps(docs)
    if not gaps:
        return "none of these words is in the index"
    lines = [f"{len(gaps):,} gaps between document numbers, in bits per gap:"]
    return "\n".join(lines + [f"  {n:<13}{bits:10.2f}" for n, bits in codecs.sizes(gaps).items()])


def stemming(data: Path, words: list[str]) -> str:
    """Porter against a dictionary stemmer, and stem classes split by co-occurrence"""
    bodies = [body for _, body in _pages(data, 1500)]
    statistics = TextStatistics(bodies)
    known = {word for word, count in statistics.words.items() if count >= 3}
    shown = words or ["university", "universe", "organization", "organs", "policies", "running"]
    lines = [f"{'word':<16}{'Porter':<16}dictionary"]
    lines += [f"{word:<16}{stem(word):<16}{krovetz(word, known)}" for word in shown]
    classes = stem_classes(w for w in known if w.isascii() and w.isalpha())
    wanted = {root: classes[root] for word in shown if (root := stem(word)) in classes}
    lines += ["", "words with the same Porter stem, split where they rarely meet:"]
    passages = (
        " ".join(tokens[i : i + PASSAGE])
        for tokens in map(str.split, bodies)
        for i in range(0, len(tokens), PASSAGE)
    )
    lines += ["  " + " ".join(sorted(group)) for group in refine(wanted, passages)]
    return "\n".join(lines)


def mapreduce(data: Path, words: list[str]) -> str:
    """builds an inverted index of a sample with MapReduce in four processes"""
    pages = _pages(data, 400)
    index = map_reduce(pages, index_mapper, index_reducer, workers=4)
    lines = [f"{len(pages)} pages, {len(index):,} terms"]
    for word in words or ["india"]:
        postings = index.get(stem(word.lower()), [])
        lines.append(f"{word}: {len(postings)} postings, first {postings[:1]}"[:200])
    return "\n".join(lines)


EXPERIMENTS: dict[str, Callable[[Path, list[str]], str]] = {
    "text": text,
    "associations": associations,
    "estimate": estimate,
    "compression": compression,
    "stemming": stemming,
    "mapreduce": mapreduce,
}
NEED_WORDS = {"associations", "estimate"}
