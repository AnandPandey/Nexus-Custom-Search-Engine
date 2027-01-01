"""Relevance feedback with Rocchio's algorithm, and related searches from the same terms.

The better query moves towards the centre of the pages marked relevant and away from
the others. Here the original words keep weight 1, and the best new words join them.
"""

import math
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable

from .analysis import STOPWORDS, tokenize

BETA, GAMMA = 0.75, 0.15
TERMS = 20
MAX_WORDS = 3000  # the start of a page says what it is about


def _words(text: str) -> list[tuple[str, str]]:
    """(term, word) for the words worth adding to a query."""
    found = []
    for i, token in enumerate(tokenize(text)):
        if i == MAX_WORDS:
            break
        if len(token.word) > 2 and token.word.isalpha() and token.word not in STOPWORDS:
            found.append((token.term, token.word))
    return found


def _centroid(texts: list[str], idf: Callable[[str], float]) -> dict[str, float]:
    """Mean of the unit-length log tf-idf vectors of the texts."""
    total: defaultdict[str, float] = defaultdict(float)
    for text in texts:
        counts = Counter(term for term, _ in _words(text))
        vector = {term: (1 + math.log(tf)) * idf(term) for term, tf in counts.items()}
        length = math.sqrt(sum(weight**2 for weight in vector.values())) or 1.0
        for term, weight in vector.items():
            total[term] += weight / length / len(texts)
    return total


def rocchio(
    query: Iterable[str],
    relevant: list[str],
    other: list[str],
    idf: Callable[[str], float],
    count: int = TERMS,
) -> dict[str, float]:
    """New query terms with their weights; the strongest gets BETA."""
    weights = defaultdict(float)
    for term, weight in _centroid(relevant, idf).items():
        weights[term] += BETA * weight
    for term, weight in _centroid(other, idf).items():
        weights[term] -= GAMMA * weight
    for term in query:
        weights.pop(term, None)
    best = sorted(((w, t) for t, w in weights.items() if w > 0), reverse=True)[:count]
    return {term: BETA * weight / best[0][0] for weight, term in best}


def related_searches(
    text: str, query: list[str], texts: list[str], idf: Callable[[str], float], count: int = 6
) -> list[str]:
    """The query with a word or a pair of words that several of its best pages share."""
    pages: Counter[tuple[str, ...]] = Counter()
    spelling: defaultdict[tuple[str, ...], Counter[str]] = defaultdict(Counter)
    for body in texts:
        words = _words(body)
        seen = set()
        for size in (1, 2):
            for i in range(len(words) - size + 1):
                terms = tuple(term for term, _ in words[i : i + size])
                if len(set(terms)) < size or any(term in query for term in terms):
                    continue
                seen.add(terms)
                spelling[terms][" ".join(word for _, word in words[i : i + size])] += 1
        pages.update(seen)

    def strength(terms: tuple[str, ...]) -> float:
        # A pair needs to repeat as often as a word to beat it: pairs are more specific.
        return pages[terms] * sum(idf(term) for term in terms)

    least = max(2, len(texts) // 3)
    chosen: list[tuple[str, ...]] = []
    for terms in sorted((t for t, n in pages.items() if n >= least), key=strength, reverse=True):
        if not any(set(terms) & set(other) for other in chosen):
            chosen.append(terms)
        if len(chosen) == count:
            break
    return [f"{text} {spelling[terms].most_common(1)[0][0]}" for terms in chosen]
