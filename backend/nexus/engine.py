"""Everything a search request needs, behind one thread-safe object."""

import json
import logging
import os
import threading
import time
import zlib
from collections import OrderedDict, deque
from dataclasses import replace
from functools import cached_property, lru_cache
from math import asin, cos, radians, sin, sqrt
from pathlib import Path

from . import ads, embed
from .analysis import fold
from .feedback import BETA, GAMMA, related_searches, rocchio
from .index import Snapshot, read_manifest
from .passages import passages
from .query import Query, parse
from .querylog import QueryLog
from .search import Ranking, Result, Searcher
from .segment import PostingsReader
from .semantic import VectorIndex
from .snippets import highlight, snippet
from .stemmer import stem
from .store import Store
from .suggest import Autocomplete, SpellChecker
from .topics import TOPICS, classify

log = logging.getLogger("nexus.engine")

MAX_RESULTS = 100
RELOAD_SECONDS = 2.0
MAX_RUNNING = 4  # searches at the same time
NEAR_KM = 100.0
EXPERIMENT_SHARE = 5  # percent of sessions that get the experimental ranking


def distance_km(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Great-circle distance between two (latitude, longitude) pairs."""
    lat1, lon1, lat2, lon2 = map(radians, (*a, *b))
    h = sin((lat2 - lat1) / 2) ** 2 + cos(lat1) * cos(lat2) * sin((lon2 - lon1) / 2) ** 2
    return 12742 * asin(min(1.0, sqrt(h)))


class LRUCache:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.hits = self.misses = 0
        self._items: OrderedDict = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key):
        with self._lock:
            if key in self._items:
                self._items.move_to_end(key)
                self.hits += 1
                return self._items[key]
            self.misses += 1
            return None

    def put(self, key, value) -> None:
        with self._lock:
            self._items[key] = value
            self._items.move_to_end(key)
            if len(self._items) > self.capacity:
                self._items.popitem(last=False)


class View:
    """One index generation with the structures derived from it. Never modified."""

    def __init__(
        self,
        directory: Path,
        store: Store,
        rankings: dict[str, Ranking | None],
        embedder: embed.Embedder | None,
    ):
        self.snapshot = Snapshot(directory)
        self._embedder = embedder
        vectors = VectorIndex.load(store) if embedder else None
        hosts = store.hosts()
        self.searchers = {
            name: Searcher(self.snapshot, ranking, vectors, hosts)
            for name, ranking in rankings.items()
        }
        self.searcher = self.searchers["control"]
        words = self.snapshot.words()
        self.vocabulary = len(words)
        self.speller = SpellChecker(words)
        ranks = self.snapshot.ranks
        self.autocomplete = Autocomplete([(t, ranks.get(i, 0.0)) for i, t in store.titles()])
        self.places = store.places()
        self._docs = lru_cache(maxsize=64)(self._find_docs)

    def _find_docs(self, term: str) -> set[tuple[int, int]]:
        return {
            (number, doc)
            for number, segment in enumerate(self.snapshot.segments)
            if (info := segment.lookup(term))
            for doc in PostingsReader(segment, info).docs()
        }

    def together(self, first: str, second: str) -> float:
        """P(second | first): the share of the pages with one word that have the other."""
        pages = self._docs(stem(first))
        return len(pages & self._docs(stem(second))) / len(pages) if pages else 0.0

    def idf(self, term: str) -> float:
        return self.searcher._idf(term)

    @cached_property
    def topics(self) -> dict[str, set[int]]:
        vectors = self.searcher.vectors
        return classify(vectors, self._embedder) if vectors else {}

    def near(self, name: str) -> set[int] | None:
        """Pages about places close to the named one, or None if that place is unknown."""
        wanted, ranks = fold(name), self.snapshot.ranks
        centres = [
            (ranks.get(i, 0.0), lat, lon) for i, t, lat, lon in self.places if fold(t) == wanted
        ]
        if not centres:
            return None
        centre = max(centres)[1:]
        return {i for i, _, lat, lon in self.places if distance_km(centre, (lat, lon)) <= NEAR_KM}


class Engine:
    def __init__(
        self,
        data_dir: Path,
        ranking: Ranking | None = None,
        cache_size: int = 300,
        embedder: embed.Embedder | None = None,
        experiment: dict | None = None,
    ):
        self.directory = data_dir / "index"
        # Every running search holds the text of its pages. Python computes one at a time
        # anyway, so more of them at once would cost memory and win nothing.
        self._running = threading.BoundedSemaphore(MAX_RUNNING)
        self.store = Store(data_dir / "nexus.db")
        # Online test: a few sessions get other ranking settings, and the log compares them.
        if experiment is None:
            experiment = json.loads(os.environ.get("NEXUS_EXPERIMENT") or "{}")
        self._rankings: dict[str, Ranking | None] = {"control": ranking}
        if experiment:
            self._rankings["experiment"] = replace(ranking or Ranking(), **experiment)
        logging_on = os.environ.get("NEXUS_QUERY_LOG", "on").lower() not in ("off", "0", "no")
        self.log = QueryLog(data_dir / "queries.db") if logging_on else None
        self._ads = ads.load(data_dir / "ads.json")
        # Queries are short: a few threads are as fast as many.
        self._embedder = embedder or embed.load(data_dir / "model", threads=4)
        self._cache = LRUCache(cache_size)
        self._latencies: deque[float] = deque(maxlen=1000)
        self._counts: tuple[float, dict] = (0.0, {})
        self._reload_lock = threading.Lock()
        self._view = self._open()
        self._checked = time.monotonic()

    def _open(self) -> View:
        return View(self.directory, self.store, self._rankings, self._embedder)

    def view(self) -> View:
        """The current view. A newer index is loaded in the background and swapped in."""
        stale = time.monotonic() - self._checked > RELOAD_SECONDS
        if stale and self._reload_lock.acquire(blocking=False):
            threading.Thread(target=self._reload, daemon=True).start()
        return self._view

    def _reload(self) -> None:
        try:
            generation = read_manifest(self.directory)["generation"]
            if generation != self._view.snapshot.generation:
                self._view = self._open()
                log.info("now serving index generation %d", generation)
        except Exception:
            # A damaged new index must not take down the one that works.
            log.exception("reload failed; still serving the old index")
        finally:
            self._checked = time.monotonic()
            self._reload_lock.release()

    def _variant(self, session: str) -> str:
        """The same session always gets the same ranking."""
        chosen = zlib.crc32(session.encode()) % 100 < EXPERIMENT_SHARE
        return "experiment" if "experiment" in self._rankings and session and chosen else "control"

    def search(
        self,
        text: str,
        page: int = 1,
        size: int = 10,
        *,
        like: tuple[int, ...] = (),
        unlike: tuple[int, ...] = (),
        session: str = "",
    ) -> dict:
        """One page of results. `like` and `unlike` are page ids, for relevance feedback."""
        started = time.perf_counter()
        view = self.view()
        variant = self._variant(session)
        marks = tuple(sorted(like)), tuple(sorted(unlike))
        key = (view.snapshot.generation, variant, " ".join(text.split()), page, size, marks)
        cached = self._cache.get(key)
        response = cached
        if response is None:
            with self._running:
                response = self._search(view, variant, text, page, size, marks)
            self._cache.put(key, response)
        elapsed = (time.perf_counter() - started) * 1000
        self._latencies.append(elapsed)
        query_id = None
        if self.log and session:
            shown = [hit["id"] for hit in response["results"]]
            query_id = self.log.record(session, text, page, shown, elapsed, variant)
        return {
            **response,
            "took_ms": round(elapsed, 2),
            "cached": cached is not None,
            "query_id": query_id,
        }

    def _search(self, view: View, variant: str, text: str, page: int, size: int, marks) -> dict:
        query, notes = self._understand(view, text)
        vector = self._feedback(view, query, *marks)
        searcher = view.searchers[variant]
        result = searcher.search(query, MAX_RESULTS, vector=vector)
        suggestion = self._correct(view, text, query.words)
        corrected = None
        if suggestion and not self._any_word_matches(result):
            retry, _ = self._understand(view, suggestion)
            second = searcher.search(retry, MAX_RESULTS, vector=self._feedback(view, retry, *marks))
            if self._any_word_matches(second):
                query, result, corrected, suggestion = retry, second, suggestion, None

        hits = result.hits[(page - 1) * size : page * size]
        pages = self.store.get_pages([hit.doc_id for hit in hits])
        terms = {*query.scoring, *query.expansion}
        results = []
        for hit in hits:
            # A page can vanish from the store between indexing and now.
            if (row := pages.get(hit.doc_id)) is None:
                continue
            lead = row["description"]
            if hit.passage is not None:
                # No query word to show: show the passage that is close in meaning.
                lead = passages("", row["body"])[hit.passage].removeprefix(". ")
            results.append(
                {
                    "id": hit.doc_id,
                    "url": row["url"],
                    "title": highlight(row["short_title"], terms),
                    "snippet": snippet(row["body"], terms, lead),
                    "fetched_at": row["fetched_at"],
                    "score": round(hit.score, 4),
                    "features": {name: round(v, 4) for name, v in hit.features.items()},
                }
            )
        return {
            "query": text,
            "corrected_to": corrected,
            "did_you_mean": suggestion,
            "notes": notes,
            "sponsored": [
                {"title": ad.title, "text": ad.text, "url": ad.url}
                for ad, _ in ads.auction(set(query.scoring), self._ads)
            ],
            "total": result.total,
            "total_is_exact": result.total_is_exact,
            "available": len(result.hits),  # how many can be paged through
            "documents_scored": result.scored,
            "page": page,
            "size": size,
            "results": results,
        }

    def _understand(self, view: View, text: str) -> tuple[Query, list[str]]:
        """The parsed query, with the filters that need the engine, and notes for the user."""
        query, notes = parse(text), []
        allowed: list[set[int]] = []
        for name in query.topics:
            if name in view.topics:
                allowed.append(view.topics[name])
            elif view.topics:
                notes.append(f"Unknown topic “{name}”. Topics are: {', '.join(TOPICS)}.")
            else:
                notes.append("topic: needs the language model. Install it with: nexus model")
        if query.near:
            if (pages := view.near(query.near)) is None:
                notes.append(f"No place called “{query.near}” is known, so near: was ignored.")
            else:
                allowed.append(pages)
        if allowed:
            query.only = set.intersection(*allowed)
        return query, notes

    def _feedback(self, view: View, query: Query, like: tuple, unlike: tuple):
        """Move the query towards the pages marked relevant; returns its vector."""
        vectors = view.searcher.vectors
        vector = None
        if self._embedder and vectors and query.text:
            vector = self._embedder.query(query.text)
        if like or unlike:
            pages = self.store.get_pages([*like, *unlike])
            texts = [[pages[i]["body"] for i in group if i in pages] for group in (like, unlike)]
            query.expansion = rocchio(query.scoring, *texts, view.idf)
            if vector is not None:
                vector = vector + BETA * vectors.centroid(like) - GAMMA * vectors.centroid(unlike)
                vector = vector / max(float((vector @ vector) ** 0.5), 1e-9)
        return vector

    @staticmethod
    def _any_word_matches(result: Result) -> bool:
        return any(hit.passage is None for hit in result.hits)

    @staticmethod
    def _correct(view: View, text: str, words: list[str]) -> str | None:
        corrected, previous = text, ""
        for word in words:
            better = view.speller.correct(word, previous, view.together)
            if better:
                start = corrected.lower().find(word)
                if start >= 0:
                    corrected = corrected[:start] + better + corrected[start + len(word) :]
            previous = (better or word).split()[-1]
        return corrected if corrected != text else None

    def related(self, text: str) -> list[str]:
        """Other searches worth trying: from the log, then from the best pages."""
        view = self.view()
        query, _ = self._understand(view, text)
        result = view.searcher.search(query, 10, vector=self._feedback(view, query, (), ()))
        pages = self.store.get_pages([hit.doc_id for hit in result.hits])
        texts = [" ".join(passages(p["short_title"], p["body"])) for p in pages.values()]
        found = self.log.related(text) if self.log else []
        if query.scoring and len(texts) > 2:
            found += related_searches(" ".join(text.split()), query.scoring, texts, view.idf)
        return list(dict.fromkeys(found))[:8]

    def suggest(self, prefix: str, limit: int = 8) -> list[str]:
        popular = self.log.completions(prefix) if self.log and len(prefix.strip()) > 1 else []
        titles = self.view().autocomplete.complete(prefix, limit)
        known = {title.casefold() for title in titles}
        return [*(q for q in popular if q.casefold() not in known), *titles][:limit]

    def stats(self) -> dict:
        view = self.view()
        latencies = sorted(self._latencies)

        def percentile(p: float) -> float | None:
            return round(latencies[int(p * (len(latencies) - 1))], 2) if latencies else None

        snapshot = view.snapshot
        size = sum(f.stat().st_size for s in snapshot.segments for f in s.path.iterdir())
        return {
            "index": {
                "generation": snapshot.generation,
                "documents": snapshot.num_docs,
                "segments": len(snapshot.segments),
                "vocabulary": view.vocabulary,
                "vectors": len(view.searcher.vectors or ()),
                "bytes": size,
            },
            "logging": self.log is not None,
            "crawl": self._crawl_counts(),
            "queries": {
                "recent": len(latencies),
                "p50_ms": percentile(0.5),
                "p95_ms": percentile(0.95),
                "cache_hits": self._cache.hits,
                "cache_misses": self._cache.misses,
            },
        }

    def topics(self) -> list[str]:
        """Names that topic: accepts; none without the model."""
        return list(TOPICS) if self.view().searcher.vectors else []

    def _crawl_counts(self) -> dict:
        """Counting reads whole tables, so the numbers may be a minute old."""
        counted, counts = self._counts
        if not counts or time.monotonic() - counted > 60:
            # A connection of its own, because searches would wait for a shared one.
            store = Store(self.directory.with_name("nexus.db"))
            try:
                counts = store.counts()
            finally:
                store.close()
            self._counts = time.monotonic(), counts
        return counts

    def close(self) -> None:
        self.store.close()
        if self.log:
            self.log.close()
