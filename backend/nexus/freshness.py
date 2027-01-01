"""Which pages to visit again first.

Page changes are modelled as a Poisson process: a page that changes `rate` times a day
on average is still unchanged after t days with probability e^(-rate t).

The goal is low expected age, not high freshness. Freshness counts pages that are up to
date, and is best served by giving up on pages that change all the time. Age keeps
growing while a changed page is ignored, so no page is ever given up.
"""

import math
import time
from dataclasses import dataclass

DAY = 86_400.0
UNKNOWN_RATE = 1 / 30  # changes per day, until a page has been seen twice


def change_rate(checks: int, changes: int, days: float) -> float:
    """Changes per day, estimated from `checks` visits over `days` days.

    Counting changes per day would be too low, as several changes between two visits
    look like one. This estimator corrects for it (Cho and Garcia-Molina, 2003).
    """
    if checks <= 0 or days <= 0:
        return UNKNOWN_RATE
    return -math.log((checks - changes + 0.5) / (checks + 0.5)) * checks / days


def expected_age(rate: float, days: float) -> float:
    """Days for which our copy has been out of date, on average, `days` after a visit."""
    if rate <= 0 or days <= 0:
        return 0.0
    return days + math.expm1(-rate * days) / rate


@dataclass
class Freshness:
    pages: int
    fresh: float  # expected share of pages that are up to date
    age: float  # mean expected age in days


def summary(visits: list[tuple[str, int, int, float, float]], now: float | None = None):
    """Expected freshness and age of (url, checks, changes, first, last) records."""
    now = time.time() if now is None else now
    fresh = age = 0.0
    for _, checks, changes, first, last in visits:
        rate = change_rate(checks, changes, (last - first) / DAY)
        days = max(0.0, (now - last) / DAY)
        fresh += math.exp(-rate * days)
        age += expected_age(rate, days)
    count = len(visits)
    return Freshness(count, fresh / count, age / count) if count else Freshness(0, 1.0, 0.0)


def refresh_order(visits, importance: dict[str, float], now: float | None = None) -> list[str]:
    """URLs by expected age times importance: what an old copy costs us."""
    now = time.time() if now is None else now

    def cost(visit) -> float:
        url, checks, changes, first, last = visit
        rate = change_rate(checks, changes, (last - first) / DAY)
        return expected_age(rate, (now - last) / DAY) * (0.1 + importance.get(url, 0.0))

    return [visit[0] for visit in sorted(visits, key=cost, reverse=True)]
