"""Relevance evaluation: does each ranking signal earn its place?

Judged queries live in a JSON file: [{"query": ..., "relevant": [urls]}]. The report
compares ranking configurations, from plain BM25 to the full ranking, and the classic
models of the vector space family. A difference counts only if a paired t-test says it
is unlikely to be chance.
"""

import json
import random
from dataclasses import replace
from pathlib import Path

from . import embed
from .feedback import rocchio
from .index import Snapshot
from .measures import (
    RECALL_LEVELS,
    average_precision,
    interpolated_precision,
    ndcg,
    paired_t_test,
    precision_at,
    recall_at,
    reciprocal_rank,
)
from .models import MODELS, Collection
from .query import Query, parse
from .search import Ranking, Searcher
from .semantic import VectorIndex
from .store import Store

OFF = {"pagerank": 0.0, "proximity": 0.0, "title_match": 0.0, "meaning": 0.0}
FULL = Ranking()
CONFIGURATIONS = {
    "BM25, body text only": replace(FULL, weights=(0.0, 0.0, 0.0, 0.0, 1.0), **OFF),
    "+ fields (BM25F)": replace(FULL, **OFF),
    "+ PageRank": replace(FULL, **{**OFF, "pagerank": FULL.pagerank}),
    "+ re-ranking": replace(FULL, meaning=0.0),
    "+ meaning (default)": FULL,
}


DEPTH = 100  # how far down a ranking average precision looks
NAMES = ["nDCG@10", "MAP", "P@10", "MRR", "top-1", "recall@10"]


def metrics(ranked: list[int], relevant: set[int], k: int = 10) -> dict[str, float]:
    grades = [int(doc in relevant) for doc in ranked[:k]]
    return {
        # The exponential form also tells rank 1 and 2 apart; the textbook's does not.
        "nDCG@10": ndcg(grades, k, [1] * len(relevant), exponential=True),
        "MAP": average_precision(ranked[:DEPTH], relevant),
        "P@10": precision_at(ranked, relevant, k),
        "MRR": reciprocal_rank(ranked[:k], relevant),
        "top-1": float(bool(grades) and grades[0] == 1),
        "recall@10": recall_at(ranked, relevant, k),
    }


def load(store: Store, judgments: Path) -> tuple[list[tuple[str, set[int]]], list[str]]:
    """Queries with the ids of their relevant pages, and judged URLs we do not have."""
    resolve = store.resolver()
    queries, missing = [], []
    for entry in json.loads(judgments.read_text(encoding="utf-8")):
        relevant = {resolve[url] for url in entry["relevant"] if url in resolve}
        missing += [url for url in entry["relevant"] if url not in resolve]
        if relevant:
            queries.append((entry["query"], relevant))
    return queries, missing


def embed_queries(data: Path, queries: list[str]) -> list:
    """One vector per query, or None for each without the model."""
    embedder = embed.load(data / "model")
    return [embedder.query(parse(text).text) if embedder else None for text in queries]


def pseudo_feedback(searcher: Searcher, store: Store, query: Query, vector, pages: int = 5):
    """Assume the first pages are relevant, and search again with Rocchio's new words."""
    first = searcher.search(query, pages, vector=vector).hits
    texts = [page["body"] for page in store.get_pages([hit.doc_id for hit in first]).values()]
    return replace(query, expansion=rocchio(query.scoring, texts, [], searcher._idf, count=10))


class Table:
    """Averages per ranking, each tested against one before it."""

    def __init__(self):
        self.lines = [f"{'ranking':<26}" + "".join(f"{n:>10}" for n in NAMES) + "   better?"]
        self.rows: dict[str, list[dict[str, float]]] = {}

    def add(self, label: str, rows: list[dict[str, float]], against: str | None = None) -> None:
        self.rows[label] = rows
        line = f"{label:<26}"
        line += "".join(f"{sum(row[n] for row in rows) / len(rows):>10.3f}" for n in NAMES)
        if against:
            before = [row["nDCG@10"] for row in self.rows[against]]
            t, p = paired_t_test(before, [row["nDCG@10"] for row in rows])
            if p < 0.05:
                verdict = "yes"
            elif p > 0.95:
                verdict, p = "worse", 1 - p
            else:
                verdict, p = "no proof", min(p, 1 - p)
            line += f"   {verdict} than {against!r}, p={p:.3f}"
        self.lines.append(line)


def report(data: Path, judgments: Path, *, models: bool = False) -> str:
    store = Store(data / "nexus.db")
    queries, missing = load(store, judgments)
    if not queries:
        return "none of the judged pages are in the index"
    snapshot, vectors = Snapshot(data / "index"), VectorIndex.load(store)
    embedded = embed_queries(data, [text for text, _ in queries])
    judged = [(parse(text), rel, v) for (text, rel), v in zip(queries, embedded, strict=True)]
    hosts = store.hosts()
    table = Table()

    def run(searcher: Searcher, feedback: bool = False) -> tuple[list, list]:
        ranked = []
        for query, _, vector in judged:
            if feedback:
                query = pseudo_feedback(searcher, store, query, vector)
            hits = searcher.search(query, DEPTH, vector=vector).hits
            ranked.append([hit.doc_id for hit in hits])
        rows = [metrics(r, relevant) for r, (_, relevant, _) in zip(ranked, judged, strict=True)]
        return ranked, rows

    previous = None
    for label, config in CONFIGURATIONS.items():
        searcher = Searcher(snapshot, config, vectors, hosts)
        ranked, rows = run(searcher)
        table.add(label, rows, previous)
        previous = label
    misses = [
        f"  {text!r}: reciprocal rank {row['MRR']:.2f}"
        for (text, _), row in zip(queries, rows, strict=True)
        if not row["top-1"]
    ]
    table.add("with pseudo-feedback", run(searcher, feedback=True)[1], previous)
    for share in (0.95, 0.8):
        diverse = Searcher(snapshot, replace(FULL, diversity=share), vectors, hosts)
        table.add(f"with site penalty {share}", run(diverse)[1], previous)
    if models:
        collection = Collection(snapshot)
        baseline = "+ fields (BM25F)"
        for name, model in MODELS.items():
            found = [collection.search(query, model, DEPTH) for query, _, _ in judged]
            rows = [
                metrics([doc for doc, _ in hits], relevant)
                for hits, (_, relevant, _) in zip(found, judged, strict=True)
            ]
            table.add(name, rows, baseline)
        found = [collection.zones(query, DEPTH) for query, _, _ in judged]
        rows = [
            metrics([doc for doc, _ in hits], relevant)
            for hits, (_, relevant, _) in zip(found, judged, strict=True)
        ]
        table.add("weighted zones", rows, baseline)

    curves = [
        interpolated_precision(r, relevant)
        for r, (_, relevant, _) in zip(ranked, judged, strict=True)
    ]
    curve = [sum(column) / len(curves) for column in zip(*curves, strict=True)]
    lines = [f"{len(queries)} queries, {snapshot.num_docs} documents", *table.lines]
    lines += ["", "interpolated precision of the default ranking, by recall:"]
    lines += ["  " + "  ".join(f"{level:.1f}" for level in RECALL_LEVELS)]
    lines += ["  " + " ".join(f"{value:.2f}" for value in curve)]
    if misses:
        lines += ["", "not first with the default ranking:", *misses]
    if missing:
        lines += ["", f"{len(missing)} judged pages are not in the index"]
    return "\n".join(lines)


def pool(data: Path, questions: list[str], depth: int = 10) -> list[dict]:
    """What to judge: for each query the first results of several rankings, merged.

    Judging every page for every query is impossible. Pooling assumes that a page no
    ranking finds is not relevant. The order is shuffled, so a judge cannot tell which
    ranking put a page where.
    """
    store = Store(data / "nexus.db")
    snapshot, vectors = Snapshot(data / "index"), VectorIndex.load(store)
    searchers = [Searcher(snapshot, config, vectors) for config in CONFIGURATIONS.values()]
    pools = []
    for text, vector in zip(questions, embed_queries(data, questions), strict=True):
        found = {
            hit.doc_id
            for searcher in searchers
            for hit in searcher.search(parse(text), depth, vector=vector).hits
        }
        urls = sorted(page["url"] for page in store.get_pages(list(found)).values())
        random.Random(text).shuffle(urls)
        pools.append({"query": text, "relevant": [], "to_judge": urls})
    return pools
