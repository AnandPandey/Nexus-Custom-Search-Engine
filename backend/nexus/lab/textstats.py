"""Statistics of text: Zipf's law, Heaps' law, n-grams, and estimates of result counts."""

import math
import re
from collections import Counter
from collections.abc import Iterable
from itertools import pairwise

from ..analysis import STOPWORDS
from ..index import Snapshot
from ..segment import PostingsReader
from ..stemmer import stem

_WORD = re.compile(r"[^\W_]+")


class TextStatistics:
    def __init__(self, texts: Iterable[str]):
        self.words: Counter[str] = Counter()
        self.pairs: Counter[tuple[str, str]] = Counter()
        self.total = 0
        self.growth: list[tuple[int, int]] = []  # (words read, distinct words so far)
        for text in texts:
            words = _WORD.findall(text.lower())
            self.words.update(words)
            self.pairs.update(pairwise(words))
            self.total += len(words)
            self.growth.append((self.total, len(self.words)))

    def zipf(self, ranks=(1, 2, 5, 10, 50, 100, 1000, 10_000)) -> list[tuple]:
        """(rank, word, count, rank x probability). Zipf: the last one is about 0.1."""
        ranked = self.words.most_common(max(ranks))
        return [
            (r, *ranked[r - 1], r * ranked[r - 1][1] / self.total)
            for r in ranks
            if r <= len(ranked)
        ]

    def frequency_of_frequencies(self, highest: int = 5) -> list[tuple[int, float, float]]:
        """(n, share of the vocabulary that occurs n times, Zipf's prediction 1/n(n+1))."""
        counts = Counter(self.words.values())
        return [(n, counts[n] / len(self.words), 1 / (n * (n + 1))) for n in range(1, highest + 1)]

    def heaps(self) -> tuple[float, float]:
        """(k, beta) of vocabulary = k x words^beta, by least squares on the logarithms."""
        points = [(math.log(n), math.log(v)) for n, v in self.growth if n > 1000 and v > 1]
        if len(points) < 2:
            raise ValueError("too little text to fit a curve")
        mean_x = sum(x for x, _ in points) / len(points)
        mean_y = sum(y for _, y in points) / len(points)
        spread = sum((x - mean_x) ** 2 for x, _ in points)
        beta = sum((x - mean_x) * (y - mean_y) for x, y in points) / spread
        return math.exp(mean_y - beta * mean_x), beta

    def phrases(self, count: int = 10) -> list[tuple[str, int]]:
        """Frequent word pairs without function words: most of them are real phrases."""
        useful = (
            (f"{a} {b}", n)
            for (a, b), n in self.pairs.most_common()
            if a not in STOPWORDS and b not in STOPWORDS and a.isalpha() and b.isalpha() and a != b
        )
        return [pair for pair, _ in zip(useful, range(count), strict=False)]


class ResultEstimates:
    """How many pages contain all query words, without intersecting all the lists."""

    def __init__(self, snapshot: Snapshot):
        self.snapshot = snapshot
        self.total = snapshot.stats_docs

    def docs(self, word: str) -> set[tuple[int, int]]:
        term = stem(word.lower())
        return {
            (number, doc)
            for number, segment in enumerate(self.snapshot.segments)
            if (info := segment.lookup(term))
            for doc in PostingsReader(segment, info).docs()
        }

    def actual(self, words: list[str]) -> int:
        return len(set.intersection(*map(self.docs, words)))

    def independent(self, words: list[str]) -> float:
        """N x product of f/N: too low, because words of one query belong together."""
        result = float(self.total)
        for word in words:
            result *= len(self.docs(word)) / self.total
        return result

    def from_pairs(self, a: str, b: str, c: str) -> float:
        """f(ab) x f(bc) / f(b): uses how often pairs occur together."""
        middle = self.docs(b)
        if not middle:
            return 0.0
        return len(self.docs(a) & middle) * len(self.docs(c) & middle) / len(middle)

    def from_sample(self, words: list[str], share: float = 0.2) -> float:
        """Read the start of the shortest list, and scale up what was found in it."""
        lists = sorted((self.docs(word) for word in words), key=len)
        first = sorted(lists[0])
        sample = first[: max(1, int(len(first) * share))]
        found = sum(all(doc in other for other in lists[1:]) for doc in sample)
        return found * len(first) / len(sample) if first else 0.0

    def collection_size(self, a: str, b: str) -> float:
        """N = f(a) f(b) / f(ab) for two unrelated words: sizes up an engine from outside."""
        both = self.actual([a, b])
        return len(self.docs(a)) * len(self.docs(b)) / both if both else math.inf
