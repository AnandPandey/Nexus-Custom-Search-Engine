"""SQLite storage for crawled pages, links and the crawl frontier."""

import sqlite3
import threading
import time
import zlib
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

from .extract import Page
from .urls import host_of

SCHEMA = """
CREATE TABLE IF NOT EXISTS pages (
    id           INTEGER PRIMARY KEY,
    url          TEXT NOT NULL UNIQUE,
    host         TEXT NOT NULL,
    title        TEXT NOT NULL,
    short_title  TEXT NOT NULL DEFAULT '',  -- without the site name; set when indexing
    description  TEXT NOT NULL,
    headings     TEXT NOT NULL,
    body         BLOB NOT NULL,             -- zlib-compressed text
    lang         TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    simhash      TEXT NOT NULL,             -- hex: SQLite integers are signed
    duplicate_of INTEGER,
    etag         TEXT,
    last_modified TEXT,
    fetched_at   REAL NOT NULL,
    dirty        INTEGER NOT NULL DEFAULT 1 -- changed since it was last indexed
);
CREATE INDEX IF NOT EXISTS pages_hash ON pages(content_hash);
CREATE INDEX IF NOT EXISTS pages_dirty ON pages(dirty) WHERE dirty = 1;
CREATE TABLE IF NOT EXISTS links (
    source INTEGER NOT NULL,
    target TEXT NOT NULL,
    anchor TEXT NOT NULL,
    PRIMARY KEY (source, target)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS frontier (
    url         TEXT PRIMARY KEY,
    depth       INTEGER NOT NULL,
    state       TEXT NOT NULL DEFAULT 'queued',  -- queued | done | failed | blocked
    attempts    INTEGER NOT NULL DEFAULT 0,
    note        TEXT NOT NULL DEFAULT '',
    resolved_to TEXT                             -- redirect or canonical target
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS frontier_state ON frontier(state);
CREATE TABLE IF NOT EXISTS visits (  -- how often a page was checked, and had changed
    url     TEXT PRIMARY KEY,
    checks  INTEGER NOT NULL,       -- not counting the first visit
    changes INTEGER NOT NULL,
    first   REAL NOT NULL,
    last    REAL NOT NULL
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS feeds (url TEXT PRIMARY KEY, ttl REAL, fetched REAL);
CREATE TABLE IF NOT EXISTS places (page_id INTEGER PRIMARY KEY, lat REAL, lon REAL);
CREATE TABLE IF NOT EXISTS vectors (
    page_id INTEGER PRIMARY KEY,
    version TEXT NOT NULL,  -- what was embedded, and how
    data    BLOB NOT NULL   -- float16, one row per passage
);
CREATE TABLE IF NOT EXISTS removed (id INTEGER PRIMARY KEY);  -- to delete from the index
"""
# Anchors that say nothing about the page they point to.
GENERIC_ANCHORS = frozenset(
    "next previous prev index home here click here link more read more back up top contents "
    "modules source".split()
) | {"click here", "read more", "table of contents", "learn more"}


class Store:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        # One connection shared under a lock: SQLite allows a single writer anyway.
        self._db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        self._db.execute("PRAGMA journal_mode = WAL")
        self._db.execute("PRAGMA synchronous = NORMAL")
        self._db.execute("PRAGMA busy_timeout = 10000")
        self._db.executescript(SCHEMA)

    def close(self) -> None:
        self._db.close()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._db.execute("BEGIN IMMEDIATE")
            try:
                yield self._db
            except BaseException:
                self._db.execute("ROLLBACK")
                raise
            self._db.execute("COMMIT")

    def _all(self, sql: str, *args) -> list[sqlite3.Row]:
        with self._lock:
            return self._db.execute(sql, args).fetchall()

    def _one(self, sql: str, *args) -> sqlite3.Row | None:
        with self._lock:
            return self._db.execute(sql, args).fetchone()

    # -- frontier ----------------------------------------------------------------

    def enqueue(self, urls: list[tuple[str, int]]) -> list[tuple[str, int]]:
        """Queue URLs that were never seen; returns the new ones."""
        new = []
        with self.transaction() as db:
            for url, depth in urls:
                sql = "INSERT OR IGNORE INTO frontier (url, depth) VALUES (?, ?)"
                if db.execute(sql, (url, depth)).rowcount:
                    new.append((url, depth))
        return new

    def unseen(self, urls: list[tuple[str, int]]) -> list[tuple[str, int]]:
        sql = "SELECT 1 FROM frontier WHERE url = ?"
        with self._lock:
            return [pair for pair in urls if not self._db.execute(sql, pair[:1]).fetchone()]

    def frontier_hosts(self) -> dict[str, int]:
        """How many URLs of each host were ever queued."""
        return dict(Counter(host_of(row["url"]) for row in self._all("SELECT url FROM frontier")))

    def queued(self) -> list[tuple[str, int, int]]:
        sql = "SELECT url, depth, attempts FROM frontier WHERE state = 'queued' ORDER BY depth"
        return [tuple(row) for row in self._all(sql)]

    def finish(
        self,
        url: str,
        state: str,
        note: str = "",
        attempts: int = 0,
        resolved_to: str | None = None,
    ) -> None:
        with self.transaction() as db:
            db.execute(
                "UPDATE frontier SET state = ?, note = ?, attempts = ?, resolved_to = ?"
                " WHERE url = ?",
                (state, note[:200], attempts, resolved_to, url),
            )

    def requeue_older_than(self, cutoff: float) -> int:
        """Put pages fetched before `cutoff` back in the queue, to refresh them."""
        with self.transaction() as db:
            return db.execute(
                "UPDATE frontier SET state = 'queued', attempts = 0 WHERE state = 'done'"
                " AND url IN (SELECT url FROM pages WHERE fetched_at < ?)",
                (cutoff,),
            ).rowcount

    def requeue(self, urls: list[str]) -> int:
        with self.transaction() as db:
            return db.executemany(
                "UPDATE frontier SET state = 'queued', attempts = 0"
                " WHERE url = ? AND state = 'done'",
                [(url,) for url in urls],
            ).rowcount

    def changed_since(self, pages: list[tuple[str, float]]) -> list[str]:
        """Of (url, modified) pairs, the pages we hold in an older version."""
        sql = "SELECT 1 FROM pages WHERE url = ? AND fetched_at < ?"
        with self._lock:
            return [url for url, when in pages if self._db.execute(sql, (url, when)).fetchone()]

    def save_feed(self, url: str, ttl: float) -> None:
        with self.transaction() as db:
            db.execute("INSERT OR REPLACE INTO feeds VALUES (?, ?, ?)", (url, ttl, time.time()))

    def feeds_due(self) -> list[str]:
        sql = "SELECT url FROM feeds WHERE fetched + ttl * 60 <= ?"
        return [row["url"] for row in self._all(sql, time.time())]

    def visits(self) -> list[tuple[str, int, int, float, float]]:
        """(url, checks, changes, first, last) of every stored web page."""
        sql = (
            "SELECT p.url, COALESCE(v.checks, 0), COALESCE(v.changes, 0),"
            " COALESCE(v.first, p.fetched_at), COALESCE(v.last, p.fetched_at)"
            " FROM pages p LEFT JOIN visits v ON v.url = p.url WHERE p.host != 'local'"
        )
        return [tuple(row) for row in self._all(sql)]

    def urls_below(self, prefix: str) -> set[str]:
        sql = "SELECT url FROM pages WHERE SUBSTR(url, 1, ?) = ?"
        return {row["url"] for row in self._all(sql, len(prefix), prefix)}

    # -- pages -------------------------------------------------------------------

    def validators(self, url: str) -> dict[str, str]:
        """Headers for a conditional request, if we already hold this page."""
        row = self._one("SELECT etag, last_modified FROM pages WHERE url = ?", url)
        headers = {}
        if row and row["etag"]:
            headers["If-None-Match"] = row["etag"]
        if row and row["last_modified"]:
            headers["If-Modified-Since"] = row["last_modified"]
        return headers

    @staticmethod
    def _visited(db: sqlite3.Connection, url: str, changed: bool) -> None:
        now = time.time()
        db.execute(
            "INSERT INTO visits VALUES (?, 0, 0, ?, ?) ON CONFLICT(url) DO UPDATE SET"
            " checks = checks + 1, changes = changes + ?, last = excluded.last",
            (url, now, now, int(changed)),
        )

    def touch(self, url: str) -> None:
        with self.transaction() as db:
            self._visited(db, url, changed=False)
            db.execute("UPDATE pages SET fetched_at = ? WHERE url = ?", (time.time(), url))

    def page_id(self, url: str) -> int | None:
        row = self._one("SELECT id FROM pages WHERE url = ?", url)
        return row["id"] if row else None

    def same_content(self, content_hash: str, url: str) -> int | None:
        row = self._one(
            "SELECT id FROM pages WHERE content_hash = ? AND url != ? AND duplicate_of IS NULL",
            content_hash, url,
        )  # fmt: skip
        return row["id"] if row else None

    def fingerprints(self) -> list[tuple[int, int]]:
        sql = "SELECT id, simhash FROM pages WHERE duplicate_of IS NULL AND simhash != ''"
        return [(row["id"], int(row["simhash"], 16)) for row in self._all(sql)]

    def save_page(
        self,
        url: str,
        page: Page,
        content_hash: str,
        simhash: int | None,
        duplicate_of: int | None,
        etag: str | None,
        last_modified: str | None,
    ) -> int:
        with self.transaction() as db:
            old = db.execute(
                "SELECT content_hash, title, duplicate_of FROM pages WHERE url = ?", (url,)
            ).fetchone()
            new = (content_hash, page.title, duplicate_of)
            dirty = int(old is None or tuple(old) != new)
            self._visited(db, url, changed=bool(old) and old["content_hash"] != content_hash)
            row = db.execute(
                """INSERT INTO pages (url, host, title, description, headings, body, lang,
                       content_hash, simhash, duplicate_of, etag, last_modified, fetched_at, dirty)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(url) DO UPDATE SET title = excluded.title,
                       description = excluded.description, headings = excluded.headings,
                       body = excluded.body, lang = excluded.lang,
                       content_hash = excluded.content_hash, simhash = excluded.simhash,
                       duplicate_of = excluded.duplicate_of, etag = excluded.etag,
                       last_modified = excluded.last_modified, fetched_at = excluded.fetched_at,
                       dirty = MAX(dirty, excluded.dirty)
                   RETURNING id""",
                (
                    url, host_of(url) or "local", page.title, page.description, page.headings,
                    zlib.compress(page.text.encode()), page.lang, content_hash,
                    "" if simhash is None else f"{simhash:016x}", duplicate_of,
                    etag, last_modified, time.time(), dirty,
                ),
            ).fetchone()  # fmt: skip
            page_id = row["id"]
            db.execute("DELETE FROM links WHERE source = ?", (page_id,))
            db.executemany(
                "INSERT OR IGNORE INTO links VALUES (?, ?, ?)",
                [(page_id, target, anchor) for target, anchor in page.links],
            )
            return page_id

    def remove_page(self, url: str) -> None:
        """Forget a page that is gone (404/410) or now asks not to be indexed."""
        with self.transaction() as db:
            row = db.execute("SELECT id FROM pages WHERE url = ?", (url,)).fetchone()
            if row:
                db.execute("INSERT OR IGNORE INTO removed VALUES (?)", (row["id"],))
                db.execute("DELETE FROM links WHERE source = ?", (row["id"],))
                db.execute("DELETE FROM pages WHERE id = ?", (row["id"],))
                # Its copies must be judged again, as originals.
                db.execute(
                    "UPDATE pages SET duplicate_of = NULL, dirty = 1 WHERE duplicate_of = ?",
                    (row["id"],),
                )

    # -- indexing ----------------------------------------------------------------

    def shorten_titles(self, shorten: Callable[[list[str]], list[str]]) -> None:
        """Recompute the short titles of each host; a changed one makes its page dirty."""
        hosts = defaultdict(list)
        for row in self._all("SELECT id, host, title, short_title FROM pages"):
            hosts[row["host"]].append(row)
        changed = [
            (short, row["id"])
            for rows in hosts.values()
            for row, short in zip(rows, shorten([r["title"] for r in rows]), strict=True)
            if short != row["short_title"]
        ]
        with self.transaction() as db:
            db.executemany("UPDATE pages SET short_title = ?, dirty = 1 WHERE id = ?", changed)

    def pages_to_index(self, everything: bool) -> Iterator[sqlite3.Row]:
        where = "" if everything else "WHERE dirty = 1"
        for row in self._all(f"SELECT id FROM pages {where} ORDER BY id"):
            page = self._one("SELECT * FROM pages WHERE id = ?", row["id"])
            if page is not None:
                yield page

    def removed(self) -> list[int]:
        return [row["id"] for row in self._all("SELECT id FROM removed")]

    def mark_indexed(self, pages: list[tuple[int, float]], removed: list[int]) -> None:
        with self.transaction() as db:
            # A page fetched again while we were indexing stays dirty.
            db.executemany("UPDATE pages SET dirty = 0 WHERE id = ? AND fetched_at = ?", pages)
            db.executemany("DELETE FROM removed WHERE id = ?", [(i,) for i in removed])

    def resolver(self) -> dict[str, int]:
        """URL -> page id, following redirects, canonical links and duplicates."""
        ids, duplicates = {}, {}
        for row in self._all("SELECT id, url, duplicate_of FROM pages"):
            ids[row["url"]] = row["id"]
            if row["duplicate_of"]:
                duplicates[row["id"]] = row["duplicate_of"]
        alias = {
            row["url"]: row["resolved_to"]
            for row in self._all("SELECT url, resolved_to FROM frontier WHERE resolved_to != ''")
        }
        resolved = dict(ids)
        for url in alias:
            target, hops = url, 0
            while target not in ids and target in alias and hops < 10:
                target, hops = alias[target], hops + 1
            if target in ids:
                resolved[url] = ids[target]
        return {url: duplicates.get(page, page) for url, page in resolved.items()}

    def link_graph(self) -> tuple[dict[int, set[int]], dict[int, str]]:
        """Edges between pages, and for each page the distinct anchor texts pointing to it."""
        resolve = self.resolver()
        edges: defaultdict[int, set[int]] = defaultdict(set)
        anchors: defaultdict[int, dict[str, None]] = defaultdict(dict)
        for row in self._all("SELECT source, target, anchor FROM links"):
            target = resolve.get(row["target"])
            if target is None or target == row["source"]:
                continue
            edges[row["source"]].add(target)
            anchor = row["anchor"].strip()
            if anchor and anchor.lower() not in GENERIC_ANCHORS and len(anchors[target]) < 25:
                anchors[target].setdefault(anchor.lower())
        return edges, {page: " | ".join(texts) for page, texts in anchors.items()}

    def canonical_ids(self) -> list[int]:
        return [r["id"] for r in self._all("SELECT id FROM pages WHERE duplicate_of IS NULL")]

    # -- vectors -----------------------------------------------------------------

    def pages_without_vectors(self, method: str) -> list[int]:
        """Pages that are new, changed, or were embedded with another method."""
        sql = (
            "SELECT p.id FROM pages p LEFT JOIN vectors v ON v.page_id = p.id"
            " WHERE p.duplicate_of IS NULL"
            " AND v.version IS NOT ? || ' ' || p.content_hash || ' ' || p.short_title"
            " ORDER BY p.id"
        )
        return [row["id"] for row in self._all(sql, method)]

    def save_vectors(self, method: str, rows: list[tuple[dict, bytes]]) -> None:
        with self.transaction() as db:
            db.executemany(
                "INSERT OR REPLACE INTO vectors VALUES (?, ?, ?)",
                [
                    (page["id"], f"{method} {page['content_hash']} {page['short_title']}", data)
                    for page, data in rows
                ],
            )

    def drop_stale_vectors(self) -> None:
        with self.transaction() as db:
            db.execute(
                "DELETE FROM vectors WHERE page_id NOT IN"
                " (SELECT id FROM pages WHERE duplicate_of IS NULL)"
            )

    def vectors(self, method: str) -> list[tuple[int, bytes]]:
        sql = "SELECT page_id, data FROM vectors WHERE version LIKE ? || ' %' ORDER BY page_id"
        return [tuple(row) for row in self._all(sql, method)]

    # -- serving -----------------------------------------------------------------

    def get_pages(self, ids: list[int]) -> dict[int, dict]:
        if not ids:
            return {}
        marks = ",".join("?" * len(ids))
        rows = self._all(f"SELECT * FROM pages WHERE id IN ({marks})", *ids)
        return {r["id"]: {**dict(r), "body": zlib.decompress(r["body"]).decode()} for r in rows}

    def urls(self) -> dict[int, str]:
        return {row["id"]: row["url"] for row in self._all("SELECT id, url FROM pages")}

    def all_pages(self) -> Iterator[dict]:
        ids = sorted(self.urls())
        for start in range(0, len(ids), 200):
            yield from self.get_pages(ids[start : start + 200]).values()

    def hosts(self) -> dict[int, str]:
        return {row["id"]: row["host"] for row in self._all("SELECT id, host FROM pages")}

    def save_places(self, places: list[tuple[int, tuple[float, float] | None]]) -> None:
        with self.transaction() as db:
            db.executemany("DELETE FROM places WHERE page_id = ?", [(i,) for i, _ in places])
            db.executemany(
                "INSERT INTO places VALUES (?, ?, ?)", [(i, *at) for i, at in places if at]
            )

    def places(self) -> list[tuple[int, str, float, float]]:
        """(page id, title, latitude, longitude) of pages about a place."""
        sql = "SELECT id, short_title, lat, lon FROM places JOIN pages ON id = page_id"
        return [tuple(row) for row in self._all(sql)]

    def titles(self) -> list[tuple[int, str]]:
        sql = "SELECT id, short_title FROM pages WHERE duplicate_of IS NULL"
        return [(row["id"], row["short_title"]) for row in self._all(sql)]

    def counts(self) -> dict:
        states = self._all("SELECT state, COUNT(*) AS n FROM frontier GROUP BY state")
        row = self._one(
            "SELECT COUNT(*) AS pages, COUNT(duplicate_of) AS duplicates,"
            " COUNT(DISTINCT host) AS hosts, MAX(fetched_at) AS last_fetch FROM pages"
        )
        links = self._one("SELECT COUNT(*) AS n FROM links")
        return {**dict(row), "links": links["n"], "frontier": {r["state"]: r["n"] for r in states}}
