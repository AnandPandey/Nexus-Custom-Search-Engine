"""Effectiveness measures and significance tests.

A ranking is given either as the list of document ids with the set of relevant ones,
or, for graded measures, as the list of relevance grades in rank order.
"""

import math
from collections.abc import Hashable, Sequence, Set

RECALL_LEVELS = [level / 10 for level in range(11)]


def precision_at(ranked: Sequence[Hashable], relevant: Set, k: int) -> float:
    """Missing results count as misses: 3 good results out of 3 is not P@10 = 1."""
    return sum(doc in relevant for doc in ranked[:k]) / k


def recall_at(ranked: Sequence[Hashable], relevant: Set, k: int) -> float:
    return sum(doc in relevant for doc in ranked[:k]) / len(relevant)


def f_measure(precision: float, recall: float, alpha: float = 0.5) -> float:
    """Weighted harmonic mean; a larger alpha puts more weight on precision."""
    if not precision or not recall:
        return 0.0
    return 1 / (alpha / precision + (1 - alpha) / recall)


def average_precision(ranked: Sequence[Hashable], relevant: Set) -> float:
    """Mean precision at the ranks of the relevant documents; unfound ones count as 0."""
    found, total = 0, 0.0
    for rank, doc in enumerate(ranked, start=1):
        if doc in relevant:
            found += 1
            total += found / rank
    return total / len(relevant)


def reciprocal_rank(ranked: Sequence[Hashable], relevant: Set) -> float:
    return next((1 / rank for rank, doc in enumerate(ranked, 1) if doc in relevant), 0.0)


def dcg(grades: Sequence[float], k: int, *, exponential: bool = False) -> float:
    """Discounted cumulative gain.

    The textbook form divides by log2(rank) from rank 2 on. The exponential form, which
    web search companies use, is (2^grade - 1) / log2(rank + 1): it rewards highly
    relevant documents more, and also tells ranks 1 and 2 apart.
    """
    if exponential:
        return sum((2**g - 1) / math.log2(i + 1) for i, g in enumerate(grades[:k], start=1))
    return sum(g / max(1.0, math.log2(i)) for i, g in enumerate(grades[:k], start=1))


def ndcg(
    grades: Sequence[float],
    k: int,
    judged: Sequence[float] | None = None,
    *,
    exponential: bool = False,
) -> float:
    """DCG divided by that of the perfect ranking of all `judged` grades."""
    ideal = sorted(grades if judged is None else judged, reverse=True)
    best = dcg(ideal, k, exponential=exponential)
    return dcg(grades, k, exponential=exponential) / best if best else 0.0


def interpolated_precision(ranked: Sequence[Hashable], relevant: Set) -> list[float]:
    """Precision at recall 0.0, 0.1, ... 1.0: the highest one at that recall or beyond."""
    points, found = [], 0
    for rank, doc in enumerate(ranked, start=1):
        if doc in relevant:
            found += 1
            points.append((found / len(relevant), found / rank))
    return [
        max((p for recall, p in points if recall >= level - 1e-9), default=0.0)
        for level in RECALL_LEVELS
    ]


def kendall_tau(agree: int, disagree: int) -> float:
    """Agreement between two rankings, counted in preferences: 1 same, -1 reversed."""
    return (agree - disagree) / (agree + disagree) if agree + disagree else 0.0


def preference_tau(ranked: Sequence[Hashable], preferences: list[tuple]) -> float:
    """Kendall's tau between a ranking and (better, worse) pairs, e.g. from clicks."""
    place = {doc: rank for rank, doc in enumerate(ranked)}
    last = len(place)
    agree = disagree = 0
    for better, worse in preferences:
        gap = place.get(worse, last) - place.get(better, last)
        agree += gap > 0
        disagree += gap < 0
    return kendall_tau(agree, disagree)


def student_tail(t: float, degrees: int) -> float:
    """P(T > t) for Student's t distribution, by Simpson's rule on its density."""
    log_scale = math.lgamma((degrees + 1) / 2) - math.lgamma(degrees / 2)
    scale = math.exp(log_scale) / math.sqrt(degrees * math.pi)

    def density(x: float) -> float:
        return scale * (1 + x * x / degrees) ** (-(degrees + 1) / 2)

    steps, end = 2000, min(abs(t), 60.0)
    width = end / steps
    inner = sum((4 if i % 2 else 2) * density(i * width) for i in range(1, steps))
    area = (density(0) + inner + density(end)) * width / 3
    tail = max(0.0, 0.5 - area)
    return tail if t >= 0 else 1 - tail


def paired_t_test(before: Sequence[float], after: Sequence[float]) -> tuple[float, float]:
    """(t, p) for "after is better than before", one-sided, one value per query.

    p is the chance of a gain at least this large if the two were equally good.
    """
    differences = [b - a for a, b in zip(before, after, strict=True)]
    n = len(differences)
    mean = sum(differences) / n if n else 0.0
    if n < 2:
        return 0.0, 1.0
    variance = sum((d - mean) ** 2 for d in differences) / (n - 1)
    if variance < 1e-18:  # the same change everywhere, usually none at all
        return (0.0, 1.0) if mean <= 0 else (math.inf, 0.0)
    t = mean / math.sqrt(variance / n)
    return t, student_tail(t, n - 1)
