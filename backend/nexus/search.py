"""Retrieval and ranking.

Two phases, as in most production engines:

1. Retrieval: BM25F plus a static PageRank prior over the whole index, using
   Block-Max WAND (Ding & Suel, 2011) to skip blocks that cannot reach the top k.
2. Re-ranking: the best `rerank_depth` candidates get features that need term
   positions (proximity, title match), too costly for every document.

Words miss pages that say the same thing differently. So when vectors are available,
the pages closest to the query in meaning join the candidates, and closeness becomes
one more re-ranking feature.
"""

import math
from bisect import bisect_left
from collections import Counter
from dataclasses import dataclass, field
from functools import cached_property
from heapq import heappush, heapreplace
from operator import attrgetter

from .index import Snapshot
from .query import TITLE, Phrase, Query
from .segment import NUM_FIELDS, PostingsReader, Segment
from .semantic import VectorIndex

END = 1 << 62
# Bounds and scores add the same floats in a different order; keep bounds on top.
SLACK = 1 + 1e-9


@dataclass(frozen=True)
class Ranking:
    k1: float = 1.2
    #                               title headings anchor url  body
    weights: tuple[float, ...] = (4.0, 2.0, 2.0, 1.5, 1.0)
    length_norm: tuple[float, ...] = (0.5, 0.6, 0.3, 0.3, 0.3)
    # Chosen with `nexus tune`; see the README for how much they help.
    pagerank: float = 0.4
    proximity: float = 0.5
    title_match: float = 0.5
    rerank_depth: int = 100
    meaning: float = 0.25  # relative to a page that matches every word perfectly
    meaning_depth: int = 50
    # Unrelated texts still have a cosine of 0.4 to 0.6 with this model.
    meaning_floor: float = 0.6
    # Pages without any query word are only added if the best page is closer than this.
    # Nonsense like "asdfgh" reaches 0.65 somewhere; real questions reached at least 0.68.
    meaning_sure: float = 0.67
    # The n-th result from one site keeps this share of its score to the power n-1.
    diversity: float = 1.0


@dataclass
class Hit:
    doc_id: int
    score: float
    segment: int
    local: int
    features: dict[str, float] = field(default_factory=dict)
    passage: int | None = None  # set if the page was found by meaning alone


@dataclass
class Result:
    hits: list[Hit]
    total: int
    total_is_exact: bool
    scored: int  # documents fully scored: shows how much the pruning saves


class Cursor:
    """Walks the postings of one term in document order, decoding blocks lazily."""

    def __init__(self, term: str, reader: PostingsReader, idf: float, norms, k1: float, weights):
        self.term = term
        self.reader = reader
        self.idf = idf
        self.k1 = k1
        self.norms = norms
        self.last_docs = reader.last_docs
        self.block = -1
        self.shallow = 0
        self.doc = -1
        self._positions_block = -1
        self.block_bounds = []
        for bounds in reader.bounds():
            # The norm is weight / (1 - b + b * length / average). The stored minimum
            # length gives its maximum, so the bound holds for any weights and
            # average length, and adding documents never invalidates old segments.
            top = sum(
                tf * weights(f, bounds[NUM_FIELDS + f])
                for f, tf in enumerate(bounds[:NUM_FIELDS])
                if tf
            )
            self.block_bounds.append(idf * top / (k1 + top) * SLACK)
        self.bound = max(self.block_bounds)
        self.seek(0)

    def _load(self, block: int) -> None:
        self.block = block
        self.docs, self.tfs = self.reader.read(block)
        self.columns = [(tf, self.norms[f]) for f, tf in enumerate(self.tfs) if tf is not None]

    def seek(self, target: int) -> None:
        """Move to the first document >= target."""
        if self.doc >= target:
            return
        block = self.block
        if block < 0 or self.last_docs[block] < target:
            block = bisect_left(self.last_docs, target, max(block, 0))
            if block == len(self.last_docs):
                self.doc = END
                return
            self._load(block)
            self.index = 0
        self.index = bisect_left(self.docs, target, self.index)
        self.doc = self.docs[self.index]

    def block_bound(self, target: int) -> float:
        """Best possible score in the block that may hold target, without decoding it."""
        self.shallow = bisect_left(self.last_docs, target, self.shallow)
        if self.shallow == len(self.last_docs):
            self.shallow -= 1
            return 0.0
        return self.block_bounds[self.shallow]

    def score(self) -> float:
        doc, i = self.doc, self.index
        tf = 0.0
        for column, norm in self.columns:
            if column[i]:
                tf += column[i] * norm[doc]
        return self.idf * tf / (self.k1 + tf)

    def positions(self) -> list[list[int]]:
        if self._positions_block != self.block:
            self._gaps = self.reader.position_gaps(self.block, self.tfs)
            self._positions_block = self.block
        return self.reader.positions_at(self._gaps, self.tfs, self.index)


class TopK:
    """Min-heap of the best k. Ties go to the document that was seen first."""

    def __init__(self, k: int):
        self.k = k
        self.heap: list[tuple[float, int, int]] = []  # score, -segment, -local
        self.threshold = -1.0

    def offer(self, score: float, segment: int, local: int) -> None:
        if len(self.heap) < self.k:
            heappush(self.heap, (score, -segment, -local))
        elif score > self.threshold:
            heapreplace(self.heap, (score, -segment, -local))
        if len(self.heap) == self.k:
            self.threshold = self.heap[0][0]


def min_distance(a: list[int], b: list[int]) -> int:
    """Smallest gap between two sorted position lists, by merging them."""
    i = j = 0
    best = END
    while i < len(a) and j < len(b):
        best = min(best, abs(a[i] - b[j]))
        if a[i] < b[j]:
            i += 1
        else:
            j += 1
    return best


class Searcher:
    def __init__(
        self,
        snapshot: Snapshot,
        ranking: Ranking | None = None,
        vectors: VectorIndex | None = None,
        hosts: dict[int, str] | None = None,
    ):
        self.snapshot = snapshot
        self.ranking = ranking or Ranking()
        self.vectors = vectors
        self.hosts = hosts or {}
        self._norms = [
            [[self._norm(f, length) for length in segment.lengths[f]] for f in range(NUM_FIELDS)]
            for segment in snapshot.segments
        ]
        ranks = snapshot.ranks
        self._priors = [
            [self.ranking.pagerank * ranks.get(doc, 0.0) for doc in segment.doc_ids]
            for segment in snapshot.segments
        ]

    def _norm(self, f: int, length: int) -> float:
        b = self.ranking.length_norm[f]
        average = self.snapshot.average_lengths[f] or 1.0
        return self.ranking.weights[f] / (1 - b + b * length / average)

    def _idf(self, term: str) -> float:
        df = self.snapshot.document_frequency(term)
        return math.log(1 + (self.snapshot.stats_docs - df + 0.5) / (df + 0.5))

    def _cursors(self, query: Query, idfs: dict[str, float], number: int) -> list[Cursor]:
        segment = self.snapshot.segments[number]
        return [
            Cursor(
                term,
                PostingsReader(segment, info),
                idfs[term],
                self._norms[number],
                self.ranking.k1,
                self._norm,
            )
            for term in [*query.scoring, *query.expansion]
            if (info := segment.lookup(term))
        ]

    def search(self, query: Query, k: int = 10, *, pruning: bool = True, vector=None) -> Result:
        """Top k hits. `pruning=False` scores every match; tests compare the two.

        `vector` is the embedded query; without it only words count.
        """
        if query.empty:
            return Result([], 0, True, 0)
        idfs = {term: self._idf(term) for term in query.scoring}
        idfs |= {term: self._idf(term) * weight for term, weight in query.expansion.items()}
        top = TopK(max(k, self.ranking.rerank_depth))
        scored = total = 0
        exact = True
        allowed: list[set[int] | None] = []  # per segment, if the query has filters
        refused: list[set[int]] = []
        for number, segment in enumerate(self.snapshot.segments):
            cursors = self._cursors(query, idfs, number)
            rejected = segment.deleted | self._excluded(query, segment)
            refused.append(rejected)
            allowed.append(None)
            if query.filtered:
                matches = allowed[-1] = self._filter(query, segment) - rejected
                if idfs:  # a filter narrows the results down; it does not add pages
                    matches &= {doc for cursor in cursors for doc in cursor.reader.docs()}
                scored += self._score_all(sorted(matches), cursors, number, top)
                total += len(matches)
            elif not cursors:
                continue
            elif len(cursors) == 1 or not pruning:
                matches = {doc for cursor in cursors for doc in cursor.reader.docs()} - rejected
                total += len(matches)
                if pruning:
                    scored += self._wand(cursors, number, rejected, top)
                else:
                    scored += self._score_all(sorted(matches), cursors, number, top)
            else:
                scored += self._wand(cursors, number, rejected, top)
                # An exact count of a union would decode everything pruning skips.
                total += max(0, max(c.reader.df for c in cursors) - len(rejected))
                exact = False
        ordered = sorted(top.heap, reverse=True)
        hits = [
            Hit(self.snapshot.segments[-s].doc_ids[-d], score, -s, -d) for score, s, d in ordered
        ]
        if not exact:
            total = max(total, len(hits))
        closeness = None
        if vector is not None and self.vectors is not None and self.ranking.meaning:
            closeness = self.vectors.closeness(vector)
            known = {hit.doc_id for hit in hits}
            depth = self.ranking.meaning_depth
            for doc_id in closeness.nearest(
                depth if closeness.best > self.ranking.meaning_sure else 0,
                self.ranking.meaning_floor,
                self._permits(allowed, refused),
            ):
                if doc_id not in known:
                    number, local = self._where[doc_id]
                    hits.append(Hit(doc_id, 0.0, number, local))
        ranked = self._rerank(query, idfs, hits, closeness)
        if self.ranking.diversity < 1 and not query.sites:
            ranked = self._diversify(ranked)
        if closeness is not None:
            total += sum(hit.passage is not None for hit in ranked)
        return Result(ranked[:k], total, exact, scored)

    @cached_property
    def _where(self) -> dict[int, tuple[int, int]]:
        return {
            doc_id: (number, local)
            for number, segment in enumerate(self.snapshot.segments)
            for local, doc_id in enumerate(segment.doc_ids)
            if local not in segment.deleted
        }

    def _permits(self, allowed, refused):
        """Filters and exclusions bind the pages found by meaning too."""

        def permits(doc_id: int) -> bool:
            if (place := self._where.get(doc_id)) is None:
                return False
            number, local = place
            if allowed[number] is not None:
                return local in allowed[number]
            return local not in refused[number]

        return permits

    # -- retrieval ---------------------------------------------------------------

    def _score_all(self, docs, cursors: list[Cursor], number: int, top: TopK) -> int:
        prior = self._priors[number]
        for doc in docs:
            score = prior[doc]
            for cursor in cursors:
                cursor.seek(doc)
                if cursor.doc == doc:
                    score += cursor.score()
            top.offer(score, number, doc)
        return len(docs)

    def _wand(self, cursors: list[Cursor], number: int, rejected, top: TopK) -> int:
        prior = self._priors[number]
        prior_bound = max(prior, default=0.0) * SLACK
        order = {id(cursor): i for i, cursor in enumerate(cursors)}
        active = list(cursors)
        by_doc = attrgetter("doc")
        scored = 0
        while True:
            active.sort(key=by_doc)
            while active and active[-1].doc == END:
                active.pop()
            # The pivot is the first document whose optimistic score beats the threshold.
            bound, pivot = prior_bound, -1
            for i, cursor in enumerate(active):
                bound += cursor.bound
                if bound > top.threshold:
                    pivot = i
                    break
            if pivot < 0:
                return scored
            doc = active[pivot].doc
            while pivot + 1 < len(active) and active[pivot + 1].doc == doc:
                pivot += 1
            leading = active[: pivot + 1]
            bound = prior_bound + sum([cursor.block_bound(doc) for cursor in leading])
            if bound <= top.threshold:
                # These blocks cannot produce a hit: jump past the one that ends first.
                target = min(cursor.last_docs[cursor.shallow] for cursor in leading) + 1
                if pivot + 1 < len(active):
                    target = min(target, active[pivot + 1].doc)
                target = max(target, doc + 1)
                for cursor in leading:
                    cursor.seek(target)
            elif active[0].doc == doc:
                if doc not in rejected:
                    # Add in query order so the sum equals the exhaustive one bit for bit.
                    leading.sort(key=lambda cursor: order[id(cursor)])
                    score = prior[doc]
                    for cursor in leading:
                        score += cursor.score()
                    top.offer(score, number, doc)
                    scored += 1
                for cursor in leading:
                    cursor.seek(doc + 1)
            else:
                for cursor in leading:
                    cursor.seek(doc)

    # -- filters -----------------------------------------------------------------

    @staticmethod
    def _docs(segment: Segment, term: str, f: int | None = None) -> set[int]:
        info = segment.lookup(term)
        return set(PostingsReader(segment, info).docs(f)) if info else set()

    def _phrase_docs(self, segment: Segment, phrase: Phrase) -> set[int]:
        readers = []
        for term, _ in phrase.terms:
            info = segment.lookup(term)
            if info is None:
                return set()
            readers.append(PostingsReader(segment, info))
        candidates = set.intersection(*(set(reader.docs()) for reader in readers))
        cursors = [Cursor(t, r, 0.0, [()] * NUM_FIELDS, 1.0, lambda f, n: 0.0)
                   for (t, _), r in zip(phrase.terms, readers, strict=True)]  # fmt: skip
        fields = range(NUM_FIELDS) if phrase.field is None else (phrase.field,)
        result = set()
        for doc in sorted(candidates):
            found = []
            for cursor in cursors:
                cursor.seek(doc)
                found.append(cursor.positions())
            for f in fields:
                if phrase.window is not None:
                    if self._within([positions[f] for positions in found], phrase.window):
                        result.add(doc)
                        break
                    continue
                # Shift every word back to where the phrase would start, then intersect.
                starts = [
                    {position - offset for position in positions[f]}
                    for positions, (_, offset) in zip(found, phrase.terms, strict=True)
                ]
                if set.intersection(*starts):
                    result.add(doc)
                    break
        return result

    @staticmethod
    def _within(found: list[list[int]], window: int) -> bool:
        """Do all words occur within `window` words? Slides a window over the positions."""
        events = sorted(
            (position, word) for word, places in enumerate(found) for position in places
        )
        counts = [0] * len(found)
        missing, left = len(found), 0
        for position, word in events:
            missing -= counts[word] == 0
            counts[word] += 1
            while position - events[left][0] > window:
                counts[events[left][1]] -= 1
                missing += counts[events[left][1]] == 0
                left += 1
            if not missing:
                return True
        return False

    def _either(self, segment: Segment, phrases: list[Phrase]) -> set[int]:
        return set().union(
            *(
                self._docs(segment, p.terms[0][0], p.field)
                if len(p.terms) == 1
                else self._phrase_docs(segment, p)
                for p in phrases
            )
        )

    def _filter(self, query: Query, segment: Segment) -> set[int]:
        groups = [self._docs(segment, term, f) for term, f in query.required]
        groups += [self._phrase_docs(segment, phrase) for phrase in query.phrases]
        if query.sites:
            groups.append(set().union(*(self._docs(segment, site) for site in query.sites)))
        for terms in query.filters:
            groups.append(set().union(*(self._docs(segment, term) for term in terms)))
        groups += [self._either(segment, phrases) for phrases in query.alternatives]
        if query.only is not None:
            number = self.snapshot.segments.index(segment)
            places = (self._where.get(doc_id) for doc_id in query.only)
            groups.append({place[1] for place in places if place and place[0] == number})
        return set.intersection(*groups)

    def _excluded(self, query: Query, segment: Segment) -> set[int]:
        groups = [self._docs(segment, term) for term in query.excluded]
        groups += [self._phrase_docs(segment, phrase) for phrase in query.excluded_phrases]
        return set().union(*groups)

    # -- re-ranking --------------------------------------------------------------

    def _rerank(
        self, query: Query, idfs: dict[str, float], hits: list[Hit], closeness=None
    ) -> list[Hit]:
        config = self.ranking
        by_segment: dict[int, list[Hit]] = {}
        for hit in hits:
            by_segment.setdefault(hit.segment, []).append(hit)
        idf_total = sum(idfs[term] for term in query.scoring) or 1.0
        for number, group in by_segment.items():
            cursors = self._cursors(query, idfs, number)
            for hit in sorted(group, key=lambda item: item.local):
                matched: dict[str, tuple[float, list[list[int]]]] = {}
                for cursor in cursors:
                    cursor.seek(hit.local)
                    if cursor.doc == hit.local:
                        matched[cursor.term] = (cursor.score(), cursor.positions())
                prior = self._priors[number][hit.local]
                hit.features = {
                    "bm25f": sum(matched[t][0] for t in query.scoring if t in matched),
                    "pagerank": prior,
                    "proximity": config.proximity * self._proximity(query.scoring, matched),
                    "title_match": config.title_match
                    * self._title_match(query.scoring, matched, idfs, idf_total, number, hit.local),
                }
                if query.expansion:
                    hit.features["feedback"] = sum(
                        matched[t][0] for t in query.expansion if t in matched
                    )
                if closeness is not None:
                    cosine, passage = closeness.of(hit.doc_id)
                    floor = config.meaning_floor
                    share = max(0.0, (cosine - floor) / (1 - floor))
                    # BM25 cannot exceed the sum of the idfs. Using the same scale keeps
                    # the balance between words and meaning equal for every query.
                    hit.features["meaning"] = config.meaning * idf_total * share
                    if not matched and query.scoring:
                        hit.passage = passage
                hit.score = sum(hit.features.values())
        return sorted(hits, key=lambda hit: (-hit.score, hit.segment, hit.local))

    def _diversify(self, hits: list[Hit]) -> list[Hit]:
        """Lower the later results of each site, so that other sites can rise."""
        seen: Counter[str] = Counter()
        for hit in hits:
            host = self.hosts.get(hit.doc_id)
            if host is None:
                continue
            if seen[host]:
                reduced = hit.score * self.ranking.diversity ** seen[host]
                hit.features["diversity"] = reduced - hit.score
                hit.score = reduced
            seen[host] += 1
        return sorted(hits, key=lambda hit: -hit.score)

    @staticmethod
    def _proximity(terms: list[str], matched) -> float:
        """1.0 when all neighbouring query words are adjacent in the text."""
        if len(terms) < 2:
            return 0.0
        total = 0.0
        for left, right in zip(terms, terms[1:], strict=False):
            if left in matched and right in matched:
                gap = min(
                    min_distance(matched[left][1][f], matched[right][1][f])
                    for f in range(NUM_FIELDS)
                )
                if gap < END:
                    total += 1 / max(1, gap)
        return total / (len(terms) - 1)

    def _title_match(
        self, wanted, matched, idfs, idf_total: float, number: int, local: int
    ) -> float:
        """How much of the query the title covers, and of the title the query covers."""
        length = self.snapshot.segments[number].lengths[TITLE][local]
        in_title = [t for t, (_, places) in matched.items() if places[TITLE] and t in wanted]
        if not in_title or not length:
            return 0.0
        recall = sum(idfs[term] for term in in_title) / idf_total
        return recall * min(1.0, len(in_title) / length) ** 0.5
