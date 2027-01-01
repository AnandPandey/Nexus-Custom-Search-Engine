"""Makes a small copy of the data that can go on a public server.

Two things differ from the working copy. It fits a small machine: only the most
important pages, and nothing that only the crawler needs. And it holds only pages whose
licence lets others pass them on, because the copy has the full text of every page.
"""

import sqlite3
from collections.abc import Sequence
from pathlib import Path

from .embed import Embedder
from .index import Snapshot
from .pipeline import build_index
from .store import Store

# Check a site's own terms before adding it here.
OPEN_SITES = {
    "en.wikipedia.org": "CC BY-SA 4.0",
    "en.wikivoyage.org": "CC BY-SA 4.0",
    "developer.mozilla.org": "CC BY-SA 2.5",
    "docs.python.org": "PSF License",
    "kubernetes.io": "CC BY 4.0",
    "react.dev": "CC BY 4.0",
    "go.dev": "CC BY 4.0",
    "ourworldindata.org": "CC BY 4.0",
    "doc.rust-lang.org": "MIT or Apache 2.0",
    "www.postgresql.org": "PostgreSQL License",
}
# Tables that only crawling and indexing read.
WORKING_TABLES = ("links", "frontier", "visits", "feeds", "removed")


def choose(data: Path, count: int, sites: list[str], wanted: Sequence[str] = ()) -> list[int]:
    """The ids of the best pages: the wanted addresses, then by PageRank.

    PageRank alone prefers countries and years, which every article links to, over what
    people look for. Half of the remaining places are shared equally, or the largest site
    would push out the rest. The other half goes to the best pages that are left.
    """
    store = Store(data / "nexus.db")
    hosts, ranks, resolve = store.hosts(), Snapshot(data / "index").ranks, store.resolver()
    store.close()
    ordered = sorted((i for i in ranks if hosts.get(i) in sites), key=lambda i: -ranks[i])
    allowed = set(ordered)
    chosen = list(dict.fromkeys(i for url in wanted if (i := resolve.get(url)) in allowed))[:count]
    ordered = [page for page in ordered if page not in set(chosen)]
    share = (count - len(chosen)) // (2 * len(sites))
    first: dict[str, list[int]] = {site: [] for site in sites}
    rest = []
    for page in ordered:
        group = first[hosts[page]]
        (group if len(group) < share else rest).append(page)
    chosen += [page for group in first.values() for page in group]
    return sorted(chosen + rest[: count - len(chosen)])


def publish(
    data: Path,
    target: Path,
    count: int,
    sites: list[str],
    embedder: Embedder | None,
    wanted: Sequence[str] = (),
) -> dict:
    """Write the small copy to an empty folder."""
    if target.exists() and any(target.iterdir()):
        raise FileExistsError(f"{target} is not empty")
    pages = choose(data, count, sites, wanted)
    store = Store(target / "nexus.db")
    database = sqlite3.connect(target / "nexus.db", isolation_level=None)
    database.execute("ATTACH ? AS source", (str(data / "nexus.db"),))
    database.execute("CREATE TEMP TABLE chosen (id INTEGER PRIMARY KEY)")
    database.execute("BEGIN")
    database.executemany("INSERT INTO chosen VALUES (?)", [(page,) for page in pages])
    for table, key in (("pages", "id"), ("links", "source"), ("vectors", "page_id")):
        columns = ", ".join(row[1] for row in database.execute(f"PRAGMA main.table_info({table})"))
        database.execute(
            f"INSERT INTO main.{table} ({columns}) SELECT {columns} FROM source.{table}"
            f" WHERE {key} IN (SELECT id FROM chosen)"
        )
    # Redirects, so that links to an old address still count for the page.
    database.execute(
        "INSERT INTO main.frontier SELECT * FROM source.frontier WHERE resolved_to IS NOT NULL"
    )
    database.execute("COMMIT")
    database.execute("DETACH source")
    database.close()

    summary = build_index(store, target / "index", full=True, embedder=embedder)
    store.close()
    database = sqlite3.connect(target / "nexus.db", isolation_level=None)
    for table in WORKING_TABLES:
        database.execute(f"DELETE FROM {table}")
    database.execute("VACUUM")
    # Everything into the one file, so that the folder can be copied.
    database.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    database.close()
    return {"pages": summary["indexed"], "sites": sites}
