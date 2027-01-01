"""Chooses ranking weights with two-fold cross-validation.

Weights picked and scored on the same queries look better than they are. Here each
half of the queries is scored with weights chosen on the other half.
"""

from dataclasses import replace
from itertools import product
from pathlib import Path

from .evaluation import embed_queries, load, metrics
from .index import Snapshot
from .query import parse
from .search import Hit, Ranking, Searcher
from .semantic import VectorIndex
from .store import Store

GRID = {
    # How strongly long pages are held back: b of BM25, for the body field.
    "body_length": (0.1, 0.3, 0.5, 0.75),
    "pagerank": (0.0, 0.4, 1.5),
    "proximity": (0.0, 0.5, 1.0),
    "title_match": (0.0, 0.5, 1.0, 2.0),
    "meaning": (0.0, 0.25, 0.5, 1.0),
}


def tune(data: Path, judgments: list[Path]) -> str:
    store = Store(data / "nexus.db")
    queries = [pair for path in judgments for pair in load(store, path)[0]]
    embedded = embed_queries(data, [text for text, _ in queries])
    parsed = [(parse(text), rel, v) for (text, rel), v in zip(queries, embedded, strict=True)]
    snapshot, vectors = Snapshot(data / "index"), VectorIndex.load(store)
    relevant = [rel for _, rel, _ in parsed]
    # The score is a weighted sum, so one search per query gives the features for every
    # setting. Only the first two also take part in retrieval and need their own run.
    others = list(GRID)[2:]
    scores: dict[tuple[float, ...], list[float]] = {}
    for b, weight in product(GRID["body_length"], GRID["pagerank"]):
        norms = (*Ranking().length_norm[:-1], b)
        ranking = replace(
            Ranking(), length_norm=norms, pagerank=weight, **dict.fromkeys(others, 1.0)
        )
        searcher = Searcher(snapshot, ranking, vectors)
        candidates = [searcher.search(query, 1000, vector=v).hits for query, _, v in parsed]
        for values in product(*(GRID[name] for name in others)):
            weights = dict(zip(others, values, strict=True))

            def score(hit: Hit, weights=weights) -> float:
                return sum(weights.get(name, 1.0) * x for name, x in hit.features.items())

            scores[b, weight, *values] = [
                metrics([h.doc_id for h in sorted(hits, key=score, reverse=True)], rel)["nDCG@10"]
                for hits, rel in zip(candidates, relevant, strict=True)
            ]

    def mean(values: tuple[float, ...], fold: slice) -> float:
        part = scores[values][fold]
        return sum(part) / len(part)

    def best(fold: slice) -> tuple[float, ...]:
        # On a tie prefer the smaller weights: the simpler model.
        return max(scores, key=lambda values: (round(mean(values, fold), 6), -sum(values)))

    even, odd, every = slice(0, None, 2), slice(1, None, 2), slice(None)
    lines = [f"{len(scores)} settings, {len(queries)} queries; weights: {', '.join(GRID)}"]
    held_out = []
    for name, train, test in (("A", even, odd), ("B", odd, even)):
        chosen = best(train)
        held_out.append(mean(chosen, test))
        lines.append(
            f"fold {name}: chose {chosen}, nDCG@10 {mean(chosen, train):.3f} on its own half,"
            f" {held_out[-1]:.3f} on the other"
        )
    chosen = best(every)
    lines.append(f"held-out nDCG@10: {sum(held_out) / 2:.3f}")
    plain = (0.75, *[0.0] * (len(GRID) - 1))  # BM25F with the usual b
    lines.append(f"no extra signals:  {mean(plain, every):.3f}")
    lines.append(f"best on all queries: {chosen}, {mean(chosen, every):.3f} (optimistic)")
    return "\n".join(lines)
