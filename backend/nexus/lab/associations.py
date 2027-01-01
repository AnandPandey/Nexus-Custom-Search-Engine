"""Which words belong together, by how often they share a page or a few words of text."""

import math
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable

from ..analysis import STOPWORDS, tokenize
from ..stemmer import stem

# Each takes: windows with both, with a, with b, and all windows.


def dice(both: int, a: int, b: int, n: int) -> float:
    """Share of their occurrences that the words have in common."""
    return 2 * both / (a + b)


def mutual_information(both: int, a: int, b: int, n: int) -> float:
    """How much likelier together than by chance. Favours rare words."""
    return math.log2(n * both / (a * b)) if both else 0.0


def expected_mutual_information(both: int, a: int, b: int, n: int) -> float:
    """Mutual information weighted by how often it applies. Favours common words."""
    return both / n * mutual_information(both, a, b, n)


def chi_squared(both: int, a: int, b: int, n: int) -> float:
    """Squared distance from chance, relative to chance. Favours rare words too."""
    expected = a * b / n
    return (both - expected) ** 2 / expected


MEASURES: dict[str, Callable[[int, int, int, int], float]] = {
    "Dice": dice,
    "MI": mutual_information,
    "EMIM": expected_mutual_information,
    "chi-squared": chi_squared,
}


class Cooccurrence:
    """Counts words and their neighbours. A window is a whole text, or `size` words."""

    def __init__(self, texts: Iterable[str], word: str, size: int | None = None):
        self.word = word.lower()
        self.windows = 0
        self.single: Counter[str] = Counter()
        self.both: Counter[str] = Counter()
        for text in texts:
            words = [token.word for token in tokenize(text)]
            for start in range(0, len(words), size or max(1, len(words))):
                window = set(words[start : start + size] if size else words)
                self.windows += 1
                self.single.update(window)
                if self.word in window:
                    self.both.update(window)

    def strongest(self, measure: str, count: int = 10, least: int = 3) -> list[tuple[str, float]]:
        score = MEASURES[measure]
        a = self.single[self.word]
        scored = [
            (score(both, a, self.single[other], self.windows), other)
            for other, both in self.both.items()
            if both >= least and other != self.word and other not in STOPWORDS and other.isalpha()
        ]
        return [(other, value) for value, other in sorted(scored, reverse=True)[:count]]


def stem_classes(words: Iterable[str]) -> dict[str, set[str]]:
    """All words that the stemmer turns into the same stem."""
    classes = defaultdict(set)
    for word in words:
        classes[stem(word)].add(word)
    return {root: members for root, members in classes.items() if len(members) > 1}


def refine(classes: dict[str, set[str]], texts: Iterable[str], least: float = 0.02) -> list[set]:
    """Split stem classes that join unrelated words, such as "universe" and "university".

    Variants of one word tend to occur close together, so pass passages, not long pages.
    Words of a class are linked when their Dice coefficient is high enough, and each
    connected group is a new class.
    """
    class_of = {word: root for root, members in classes.items() for word in members}
    single: Counter[str] = Counter()
    both: Counter[tuple[str, str]] = Counter()
    for text in texts:
        found = defaultdict(set)
        for word in {token.word for token in tokenize(text)} & class_of.keys():
            single[word] += 1
            found[class_of[word]].add(word)
        for members in found.values():
            ordered = sorted(members)
            both.update((a, b) for i, a in enumerate(ordered) for b in ordered[i + 1 :])
    links = defaultdict(set)
    for (a, b), count in both.items():
        if dice(count, single[a], single[b], 0) >= least:
            links[a].add(b)
            links[b].add(a)
    refined, seen = [], set()
    for word in sorted(class_of):
        if word in seen:
            continue
        group, waiting = set(), [word]
        while waiting:
            if (current := waiting.pop()) not in group:
                group.add(current)
                waiting += links[current] - group
        seen |= group
        refined.append(group)
    return refined
