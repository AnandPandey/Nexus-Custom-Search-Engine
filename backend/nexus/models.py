"""The classic retrieval models, on the same index, to compare with BM25F.

Scoring is term-at-a-time: one posting list after the other adds to an accumulator per
document. The live engine works document-at-a-time instead (`search.py`), which allows
skipping. Both read the same postings, so a difference in quality comes from the model.
"""

import math
from dataclasses import dataclass

import numpy as np

from .index import Snapshot
from .query import Query
from .segment import NUM_FIELDS, PostingsReader

#          title headings anchor url  body
ZONES = (0.35, 0.15, 0.20, 0.05, 0.25)


@dataclass(frozen=True)
class VectorModel:
    """A variant of the vector space model: score = sum of tf weight x idf / norm."""

    tf: str = "raw"  # binary | raw | log | bounded
    idf: bool = True
    norm: str = "none"  # none | cosine | pivoted
    slope: float = 0.2
    bound: float = 2.0  # "bounded": (n+1) tf / (n+tf) is 1 for tf = 1 and never above n+1


MODELS = {
    "binary": VectorModel("binary", idf=False),
    "raw tf": VectorModel("raw", idf=False),
    "tf-idf": VectorModel("raw"),
    "log tf-idf": VectorModel("log"),
    "bounded tf-idf": VectorModel("bounded"),
    "log tf-idf, cosine": VectorModel("log", norm="cosine"),
    "log tf-idf, pivoted": VectorModel("log", norm="pivoted"),
    "bounded tf-idf, pivoted": VectorModel("bounded", norm="pivoted"),
}


def tf_weight(model: VectorModel, tf: np.ndarray) -> np.ndarray:
    if model.tf == "binary":
        return np.ones_like(tf)
    if model.tf == "log":
        return 1 + np.log(tf)
    if model.tf == "bounded":
        return (model.bound + 1) * tf / (model.bound + tf)
    return tf


def normalizer(model: VectorModel, lengths: np.ndarray) -> np.ndarray | float:
    """What each document's score is divided by; `lengths` are Euclidean.

    Cosine divides by the full length, which retrieves long documents less often than
    they are relevant. Pivoting tilts that line around the average length.
    """
    if model.norm == "none":
        return 1.0
    if model.norm == "cosine":
        return np.maximum(lengths, 1e-9)
    pivot = lengths[lengths > 0].mean() if (lengths > 0).any() else 1.0
    return (1 - model.slope) * pivot + model.slope * lengths


class Collection:
    """Term statistics of a snapshot. Here a document is all its fields together."""

    def __init__(self, snapshot: Snapshot):
        self.snapshot = snapshot
        self.offsets = np.cumsum([0] + [s.num_docs for s in snapshot.segments])
        self.doc_ids = np.concatenate(
            [np.zeros(0, np.int64), *(np.array(s.doc_ids, np.int64) for s in snapshot.segments)]
        )
        self.live = np.ones(len(self.doc_ids), bool)
        for offset, segment in zip(self.offsets, snapshot.segments, strict=False):
            self.live[[offset + doc for doc in segment.deleted]] = False
        self._lengths: dict[tuple[str, bool], np.ndarray] = {}

    def postings(self, term: str) -> tuple[np.ndarray, np.ndarray]:
        """Document rows, and a matrix of term frequencies: one row per field."""
        docs, tfs = [np.zeros(0, np.int64)], [np.zeros((NUM_FIELDS, 0))]
        for offset, segment in zip(self.offsets, self.snapshot.segments, strict=False):
            if info := segment.lookup(term):
                rows, columns = self._read(PostingsReader(segment, info))
                docs.append(rows + offset)
                tfs.append(columns)
        return np.concatenate(docs), np.concatenate(tfs, axis=1)

    @staticmethod
    def _read(reader: PostingsReader) -> tuple[np.ndarray, np.ndarray]:
        docs, tfs = [], []
        for block in range(reader.num_blocks):
            rows, columns = reader.read(block)
            docs += rows
            zero = [0] * len(rows)
            tfs.append(np.array([zero if c is None else c for c in columns], float))
        return np.array(docs, np.int64), np.concatenate(tfs, axis=1)

    def idf(self, df: int) -> float:
        return math.log(len(self.doc_ids) / df)

    def lengths(self, model: VectorModel) -> np.ndarray:
        """Euclidean length of every document vector. Reads the whole index, once."""
        key = (model.tf, model.idf)
        if key not in self._lengths:
            frequency: dict[str, int] = {}
            for segment in self.snapshot.segments:
                for term, info in segment.terms():
                    frequency[term] = frequency.get(term, 0) + info.df
            squares = np.zeros(len(self.doc_ids))
            for offset, segment in zip(self.offsets, self.snapshot.segments, strict=False):
                for term, info in segment.terms():
                    if ":" in term:  # a filter, not a word
                        continue
                    docs, tfs = self._read(PostingsReader(segment, info))
                    weight = tf_weight(model, tfs.sum(axis=0))
                    if model.idf:
                        weight = weight * self.idf(frequency[term])
                    squares[docs + offset] += weight**2
            self._lengths[key] = np.sqrt(squares)
        return self._lengths[key]

    def _top(self, scores: np.ndarray, k: int) -> list[tuple[int, float]]:
        scores = np.where(self.live, scores, 0.0)
        order = np.lexsort((np.arange(len(scores)), -scores))[:k]
        return [(int(self.doc_ids[row]), float(scores[row])) for row in order if scores[row] > 0]

    def search(self, query: Query, model: VectorModel, k: int = 10) -> list[tuple[int, float]]:
        accumulators = np.zeros(len(self.doc_ids))
        for term in query.scoring:
            docs, tfs = self.postings(term)
            if len(docs):
                weight = tf_weight(model, tfs.sum(axis=0))
                accumulators[docs] += weight * (self.idf(len(docs)) if model.idf else 1.0)
        if model.norm != "none":
            accumulators = accumulators / normalizer(model, self.lengths(model))
        return self._top(accumulators, k)

    def zones(self, query: Query, k: int = 10, weights=ZONES) -> list[tuple[int, float]]:
        """Weighted zone scoring (ranked Boolean): the weights of the zones that match.

        A zone matches when it contains every query word. The weights add up to 1.
        """
        matches = np.ones((NUM_FIELDS, len(self.doc_ids)), bool)
        for term in query.scoring:
            docs, tfs = self.postings(term)
            present = np.zeros_like(matches)
            present[:, docs] = tfs > 0
            matches &= present
        return self._top(np.array(weights) @ matches, k) if query.scoring else []
