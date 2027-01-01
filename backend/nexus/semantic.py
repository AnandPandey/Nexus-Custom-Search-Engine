"""Search by meaning: a vector for every passage, compared with that of the query.

The comparison is exact: one matrix product over all passages. For 60,000 passages that
takes a few milliseconds, and it finds the true nearest ones. An approximate index such
as HNSW would pay off from around a million passages.
"""

import logging
from collections.abc import Callable

import numpy as np

from .embed import DIMENSIONS, MODEL, Embedder
from .extract import Page
from .passages import passages
from .store import Store

log = logging.getLogger("nexus.semantic")

# Part of the version of every stored vector. Raise the number when `passages` changes:
# the next indexing run then embeds every page again.
METHOD = f"{MODEL}/passages-2"
BATCH = 64  # pages


def embed_pages(store: Store, embedder: Embedder) -> int:
    """Embed new and changed pages. Saves as it goes, so it can be stopped any time."""
    store.drop_stale_vectors()
    waiting = store.pages_without_vectors(METHOD)
    done = 0
    for start in range(0, len(waiting), BATCH):
        pages = list(store.get_pages(waiting[start : start + BATCH]).values())
        texts = [passages(page["short_title"], page["body"]) for page in pages]
        matrix = embedder.passages([text for group in texts for text in group])
        rows, at = [], 0
        for page, group in zip(pages, texts, strict=True):
            data = matrix[at : at + len(group)].astype(np.float16).tobytes()
            rows.append((page, data))
            at += len(group)
        store.save_vectors(METHOD, rows)
        done += len(pages)
        if done // 1000 != (done - len(pages)) // 1000:
            log.info("%d of %d pages embedded", done, len(waiting))
    return done


class Closeness:
    """How close every page is to one query."""

    def __init__(self, index: "VectorIndex", cosines):
        self._index = index
        self._cosines = cosines
        self._best = np.maximum.reduceat(cosines, index.starts)

    def of(self, doc_id: int) -> tuple[float, int | None]:
        """Cosine of the page's best passage, and the number of that passage."""
        row = self._index.rows.get(doc_id)
        if row is None:
            return 0.0, None
        start, end = self._index.starts[row], self._index.ends[row]
        return float(self._best[row]), int(self._cosines[start:end].argmax())

    @property
    def best(self) -> float:
        return float(self._best.max(initial=0.0))

    def nearest(self, k: int, floor: float, permits: Callable[[int], bool]) -> list[int]:
        """The k closest permitted pages above the floor, closest first."""
        found = []
        for row in np.argsort(-self._best, kind="stable"):
            if len(found) == k or self._best[row] <= floor:
                break
            if permits(doc_id := self._index.doc_ids[row]):
                found.append(doc_id)
        return found


class VectorIndex:
    def __init__(self, vectors: list[tuple[int, bytes]]):
        self.doc_ids = [doc_id for doc_id, _ in vectors]
        self.rows = {doc_id: row for row, doc_id in enumerate(self.doc_ids)}
        counts = [len(data) // (2 * DIMENSIONS) for _, data in vectors]
        self.ends = np.cumsum(counts)
        self.starts = self.ends - counts
        flat = np.frombuffer(b"".join(data for _, data in vectors), np.float16)
        self._matrix = flat.reshape(-1, DIMENSIONS).astype(np.float32)

    @classmethod
    def load(cls, store: Store) -> "VectorIndex | None":
        vectors = store.vectors(METHOD)
        return cls(vectors) if vectors else None

    def __len__(self) -> int:
        return len(self._matrix)

    def centroids(self):
        """One vector per page: the mean of its passages."""
        sums = np.add.reduceat(self._matrix, self.starts)
        return sums / np.linalg.norm(sums, axis=1, keepdims=True).clip(1e-9)

    def centroid(self, doc_ids: list[int]):
        """The mean vector of some pages, or zero if none of them has vectors."""
        rows = [self.rows[doc_id] for doc_id in doc_ids if doc_id in self.rows]
        means = [self._matrix[self.starts[r] : self.ends[r]].mean(axis=0) for r in rows]
        return np.mean(means, axis=0) if means else np.zeros(DIMENSIONS, np.float32)

    def closeness(self, query) -> Closeness:
        return Closeness(self, self._matrix @ query)


def about(topic: str, embedder: Embedder) -> Callable[[Page], float]:
    """Measures how close a page is to a topic, for focused crawling."""
    wanted = embedder.query(topic)

    def closeness(page: Page) -> float:
        texts = passages(page.title, page.text)
        return float((embedder.passages(texts) @ wanted).max()) if texts else 0.0

    return closeness
