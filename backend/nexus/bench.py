"""Retrieval benchmark on a synthetic collection with Zipf-distributed words."""

import random
import tempfile
import time
from itertools import accumulate
from pathlib import Path

from .index import IndexWriter, Snapshot
from .query import parse
from .search import Ranking, Searcher

VOCABULARY = 50_000
QUERIES = 100


def _word(rank: int) -> str:
    letters = ""
    while True:
        rank, digit = divmod(rank, 20)
        letters += "bcdfghjklmnpqrstvwxz"[digit]
        if not rank:
            # Consonants only: the stemmer leaves these words alone.
            return f"q{letters}q"


def run(num_docs: int, seed: int = 7) -> str:
    rng = random.Random(seed)
    words = [_word(rank) for rank in range(VOCABULARY)]
    weights = list(accumulate(1 / (rank + 1) for rank in range(VOCABULARY)))
    lines = []
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        directory = Path(folder)
        documents = []
        for _ in range(num_docs):
            length = max(20, int(rng.lognormvariate(4.8, 0.6)))
            body = rng.choices(words, cum_weights=weights, k=length)
            documents.append({"title": " ".join(body[:5]), "body": " ".join(body)})
        tokens = sum(len(d["body"].split()) + 5 for d in documents)
        text_bytes = sum(len(d["body"]) + len(d["title"]) for d in documents)

        started = time.perf_counter()
        with IndexWriter(directory) as writer:
            for i, document in enumerate(documents):
                writer.add(i, document)
            writer.commit()
        elapsed = time.perf_counter() - started
        size = sum(p.stat().st_size for p in directory.glob("seg-*/*"))
        lines.append(
            f"indexed {num_docs:,} documents ({tokens:,} tokens) in {elapsed:.1f} s"
            f" = {num_docs / elapsed:,.0f} docs/s"
        )
        lines.append(f"index {size / 1e6:.1f} MB for {text_bytes / 1e6:.1f} MB of text")

        searcher = Searcher(Snapshot(directory), Ranking())
        lines.append(f"\n{'query':<12}{'method':<12}{'p50 ms':>9}{'p95 ms':>9}{'docs scored':>13}")
        for size_ in (2, 3, 5):
            queries = [
                # Ranks 10..3000: real queries mix common and fairly rare words.
                parse(" ".join(words[int(10 * 300 ** rng.random())] for _ in range(size_)))
                for _ in range(QUERIES)
            ]
            for name, pruning in (("exhaustive", False), ("BMW", True)):
                times, scored = [], 0
                for query in queries:
                    begin = time.perf_counter()
                    scored += searcher.search(query, 10, pruning=pruning).scored
                    times.append((time.perf_counter() - begin) * 1000)
                times.sort()
                p50, p95 = times[len(times) // 2], times[int(len(times) * 0.95)]
                lines.append(
                    f"{f'{size_} words':<12}{name:<12}{p50:>9.1f}{p95:>9.1f}"
                    f"{scored / QUERIES:>13,.0f}"
                )
    return "\n".join(lines)
