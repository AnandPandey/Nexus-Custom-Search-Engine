"""Spelling correction and autocomplete, both built from the index itself."""

from bisect import bisect_left
from collections import defaultdict
from collections.abc import Callable
from heapq import nlargest

from .analysis import fold

TRUSTED_COUNT = 5  # a word on this many pages is taken as intended
LARGE_VOCABULARY = 100_000
ERROR = 0.02  # chance of each typing error
CONTEXT = 0.9  # how much the previous word counts, next to how common a word is
_SOUNDS = {
    letter: str(code)
    for code, letters in enumerate(("bfpv", "cgjkqsxz", "dt", "l", "mn", "r"), start=1)
    for letter in letters
}


def soundex(word: str) -> str:
    """The first letter and three digits for the consonants: "robert", "rupert" -> r163."""
    code, last = word[0], _SOUNDS.get(word[0])
    for letter in word[1:]:
        digit = _SOUNDS.get(letter)
        if digit and digit != last:
            code += digit
        if letter not in "hw":  # these do not separate equal sounds; vowels do
            last = digit
    return code[:4].ljust(4, "0")


def edit_distance(a: str, b: str) -> int:
    """Edits to turn a into b; swapping two neighbouring letters counts as one."""
    before_previous: list[int] = []
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, start=1):
        row = [i]
        for j, y in enumerate(b, start=1):
            cost = min(previous[j] + 1, row[j - 1] + 1, previous[j - 1] + (x != y))
            if i > 1 and j > 1 and x == b[j - 2] and a[i - 2] == y:
                cost = min(cost, before_previous[j - 2] + 1)
            row.append(cost)
        before_previous, previous = previous, row
    return previous[-1]


def _deletes(word: str) -> set[str]:
    return {word} | {word[:i] + word[i + 1 :] for i in range(len(word))}


class SpellChecker:
    """Symmetric-delete lookup (the SymSpell idea).

    Every word is stored under itself and each of its one-letter deletions. Deleting
    from the query as well then finds all words one edit away, and many at two, with
    hash lookups instead of generating every possible edit.
    """

    def __init__(self, words: dict[str, int], min_count: int | None = None):
        # In a large vocabulary most rare words are typos or names, and they would take most
        # of the memory. In a small one even the right words are rare.
        if min_count is None:
            min_count = TRUSTED_COUNT if len(words) > LARGE_VOCABULARY else 2
        self.counts = words
        self._total = sum(words.values()) or 1
        self._index: defaultdict[str, list[str]] = defaultdict(list)
        self._sounds: defaultdict[str, list[str]] = defaultdict(list)
        for word, count in words.items():
            if count >= min_count and len(word) > 2 and word.isalpha():
                for key in _deletes(word):
                    self._index[key].append(word)
            if count >= TRUSTED_COUNT and len(word) > 4 and word.isascii():
                self._sounds[soundex(word)].append(word)

    def correct(
        self, word: str, previous: str = "", together: Callable[[str, str], float] | None = None
    ) -> str | None:
        """A better spelling, or None if the word looks fine.

        This is the noisy channel model: pick the word w with the highest P(typed | w) P(w).
        The first factor falls with the edit distance. The second mixes how common w is
        with how often it shares a page with the previous word, which `together` tells:
        "fish tink" means "fish tank", not "fish think".
        """
        own = self.counts.get(word, 0)
        # Short words have many neighbours: leave them alone if they exist at all.
        if len(word) < 3 or not word.isalpha() or (len(word) == 3 and own):
            return None
        # Names look like typos of common words ("virat", "viral"), but real typos are
        # rarely repeated across pages.
        if own >= TRUSTED_COUNT:
            return None
        candidates = {match for key in _deletes(word) for match in self._index.get(key, ())}
        candidates.discard(word)
        limit = 1 if len(word) < 6 else 2
        near = []
        for candidate in candidates:
            distance = edit_distance(word, candidate)
            # A word the index knows is only "wrong" next to a far more common one.
            if distance <= limit and self.counts[candidate] > own * 50:
                # People rarely get the first letter wrong.
                error = ERROR**distance * (0.1 if candidate[0] != word[0] else 1)
                near.append((error * self.counts[candidate] / self._total, distance, candidate))
        near.sort(reverse=True)
        if near and previous and together:
            in_context = [
                (p * (1 - CONTEXT) + CONTEXT * ERROR**distance * together(previous, w), distance, w)
                for p, distance, w in near[:10]
            ]
            near = sorted(in_context, reverse=True)
        if near and near[0][1] == 1:
            return near[0][2]
        if not own and (pair := self._split(word, together)):
            return pair
        if near:
            return near[0][2]
        return None if own else self._sounds_like(word)

    def _split(self, word: str, together: Callable[[str, str], float] | None) -> str | None:
        """ "newdelhi" -> "new delhi": a forgotten space is one more kind of error."""
        best = None
        for i in range(3, len(word) - 2):  # shorter parts are mostly noise
            left, right = word[:i], word[i:]
            counts = self.counts.get(left, 0), self.counts.get(right, 0)
            if min(counts) < TRUSTED_COUNT:
                continue
            score = together(left, right) if together else 1.0
            if score > 0 and (best is None or (score, min(counts)) > best[:2]):
                best = (score, min(counts), f"{left} {right}")
        return best[2] if best else None

    def _sounds_like(self, word: str) -> str | None:
        """The last resort: the most common word that sounds the same."""
        matches = [
            (self.counts[w], w)
            for w in self._sounds.get(soundex(word), ())
            if edit_distance(word, w) <= min(3, len(word) // 2)
        ]
        return max(matches)[1] if matches else None


class Autocomplete:
    """Prefix search over page titles, starting at any word of the title."""

    def __init__(self, titles: list[tuple[str, float]]):
        best: dict[str, tuple[str, float]] = {}
        for title, weight in titles:
            key = title.casefold()
            if title and (key not in best or best[key][1] < weight):
                best[key] = (title, weight)
        self._entries = []
        for title, weight in best.values():
            words = [folded for word in title.split() if (folded := fold(word))]
            for i in range(len(words)):
                # Matching from the first word is the better completion.
                self._entries.append((" ".join(words[i:]), weight + (i == 0), title))
        self._entries.sort()

    def complete(self, prefix: str, limit: int = 8) -> list[str]:
        prefix = " ".join(fold(word) for word in prefix.split())
        if not prefix:
            return []
        low = bisect_left(self._entries, (prefix,))
        high = bisect_left(self._entries, (prefix + "\U0010ffff",))
        # A very short prefix can match everything; cap the work.
        matches = self._entries[low : min(high, low + 5000)]
        ranked = nlargest(limit * 4, matches, key=lambda entry: entry[1])
        return list(dict.fromkeys(title for _, _, title in ranked))[:limit]
