"""The query log: what was searched and which results were opened.

It stays in a local file and holds no names or addresses, only a random number per
browser tab. Set NEXUS_QUERY_LOG=off to record nothing.

Clicks are not relevance judgments: people click what is on top. The functions below
correct for that, following chapter 8 of Croft, Metzler and Strohman.
"""

import json
import sqlite3
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS queries (
    id      INTEGER PRIMARY KEY,
    session TEXT NOT NULL,
    time    REAL NOT NULL,
    text    TEXT NOT NULL,   -- as typed
    page    INTEGER NOT NULL,
    results TEXT NOT NULL,   -- JSON list of page ids in rank order
    took_ms REAL NOT NULL,
    variant TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS queries_text ON queries(text);
CREATE TABLE IF NOT EXISTS clicks (
    query INTEGER NOT NULL,
    rank  INTEGER NOT NULL,  -- 1 is the first result of that page of results
    time  REAL NOT NULL,
    PRIMARY KEY (query, rank)
) WITHOUT ROWID;
"""


def normal(text: str) -> str:
    return " ".join(text.lower().split())


class QueryLog:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._lock = threading.Lock()
        self._db.execute("PRAGMA journal_mode = WAL")
        self._db.execute("PRAGMA synchronous = NORMAL")
        self._db.executescript(SCHEMA)

    def close(self) -> None:
        self._db.close()

    def _all(self, sql: str, *args) -> list[tuple]:
        with self._lock:
            return self._db.execute(sql, args).fetchall()

    def record(
        self, session: str, text: str, page: int, results: list[int], took_ms: float, variant: str
    ) -> int:
        with self._lock:
            return self._db.execute(
                "INSERT INTO queries (session, time, text, page, results, took_ms, variant)"
                " VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    session,
                    time.time(),
                    " ".join(text.split()),
                    page,
                    json.dumps(results),
                    took_ms,
                    variant,
                ),
            ).lastrowid

    def click(self, query: int, rank: int) -> bool:
        """False if that query never showed such a result."""
        row = self._all("SELECT results FROM queries WHERE id = ?", query)
        if not row or not 1 <= rank <= len(json.loads(row[0][0])):
            return False
        with self._lock:
            self._db.execute(
                "INSERT OR IGNORE INTO clicks VALUES (?, ?, ?)", (query, rank, time.time())
            )
        return True

    def impressions(self) -> list[tuple[str, int, list[int], set[int], str]]:
        """(query, page, results, clicked ranks, variant) for every recorded search."""
        clicks = defaultdict(set)
        for query, rank in self._all("SELECT query, rank FROM clicks"):
            clicks[query].add(rank)
        rows = self._all("SELECT id, text, page, results, variant FROM queries")
        return [(normal(t), p, json.loads(r), clicks[i], v) for i, t, p, r, v in rows]

    # -- suggestions -------------------------------------------------------------

    def completions(self, prefix: str, limit: int = 3) -> list[str]:
        """Searches starting with the prefix that at least two sessions made."""
        escaped = normal(prefix).replace("\\", "\\\\").replace("%", r"\%").replace("_", r"\_")
        rows = self._all(
            r"SELECT LOWER(text) AS q, COUNT(DISTINCT session) AS n FROM queries"
            r" WHERE text LIKE ? ESCAPE '\' AND page = 1 AND results != '[]'"
            r" GROUP BY q HAVING n >= 2 ORDER BY n DESC, q LIMIT ?",
            f"{escaped}%",
            limit,
        )
        return [text for text, _ in rows]

    def related(self, text: str, limit: int = 3) -> list[str]:
        """Searches made in the same sessions, by at least two sessions."""
        rows = self._all(
            "SELECT LOWER(b.text) AS q, COUNT(DISTINCT b.session) AS n FROM queries a"
            " JOIN queries b ON a.session = b.session AND LOWER(b.text) != LOWER(a.text)"
            " WHERE LOWER(a.text) = ? AND b.page = 1 AND b.results != '[]'"
            " GROUP BY q HAVING n >= 2 ORDER BY n DESC, q LIMIT ?",
            normal(text),
            limit,
        )
        return [query for query, _ in rows]


def preferences(results: list[int], clicked: set[int]) -> list[tuple[int, int]]:
    """(better, worse) page pairs from one search, by "skip above and skip next".

    A clicked result beats the unclicked ones above it, which were seen and passed
    over, and the unclicked one right below it.
    """
    pairs = []
    for rank in sorted(clicked):
        skipped = [r for r in range(1, rank) if r not in clicked]
        if rank + 1 <= len(results) and rank + 1 not in clicked:
            skipped.append(rank + 1)
        pairs += [(results[rank - 1], results[r - 1]) for r in skipped]
    return pairs


def click_deviation(impressions) -> dict[tuple[str, int], float]:
    """Per (query, page id): its click rate minus the usual rate at the rank it was shown.

    Positive: people chose it in spite of its place. Results are taken from page one.
    """
    shown: Counter[int] = Counter()
    clicked: Counter[int] = Counter()
    observed: defaultdict[tuple[str, int], list[tuple[int, bool]]] = defaultdict(list)
    for query, page, results, clicks, _ in impressions:
        if page != 1:
            continue
        for rank, doc in enumerate(results, start=1):
            shown[rank] += 1
            clicked[rank] += rank in clicks
            observed[query, doc].append((rank, rank in clicks))
    return {
        key: sum(hit - clicked[rank] / shown[rank] for rank, hit in events) / len(events)
        for key, events in observed.items()
    }


def variants(impressions) -> dict[str, dict[str, float]]:
    """Online test: searches, share with a click, and mean reciprocal rank of the first."""
    groups = defaultdict(list)
    for _, page, results, clicks, variant in impressions:
        if page == 1 and results:
            groups[variant].append(1 / min(clicks) if clicks else 0.0)
    return {
        name: {
            "searches": len(values),
            "clicked": round(sum(v > 0 for v in values) / len(values), 3),
            "first click MRR": round(sum(values) / len(values), 3),
        }
        for name, values in groups.items()
    }


def report(log: QueryLog) -> str:
    impressions = log.impressions()
    counts = Counter(query for query, page, *_ in impressions if page == 1)
    empty = Counter(query for query, page, results, *_ in impressions if page == 1 and not results)
    lines = [f"{sum(counts.values())} searches, {len(counts)} different"]
    lines += ["", "most frequent:"] + [f"  {n:4} {q}" for q, n in counts.most_common(10)]
    lines += ["", "without results:"] + [f"  {n:4} {q}" for q, n in empty.most_common(10)]
    lines += ["", "ranking variants:"] + [f"  {k}: {v}" for k, v in variants(impressions).items()]
    wanted = sorted(click_deviation(impressions).items(), key=lambda item: -item[1])
    lines += ["", "clicked more than their rank explains (query, page id):"]
    lines += [f"  {value:+.2f} {query!r} {doc}" for (query, doc), value in wanted[:10] if value > 0]
    return "\n".join(lines)
