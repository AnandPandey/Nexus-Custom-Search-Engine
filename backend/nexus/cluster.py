"""Search over several indexes as if they were one (document distribution).

Every index server holds a part of the pages and answers the whole query for it. The
director sends the query to all of them and merges their best results. The scores can
only be compared if all servers use the statistics of the whole collection: a word may
be rare in one part and common in another. So the director adds those up first.
"""

import zlib
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from heapq import nsmallest
from pathlib import Path

from .index import Snapshot
from .query import Query
from .search import Hit, Ranking, Searcher


def shard_of(key: str, shards: int) -> int:
    """The same answer on every machine. Crawlers use the host as the key."""
    return zlib.crc32(key.encode()) % shards


class _Shard(Snapshot):
    """One part, with the statistics of the whole."""

    def share(self, parts: list["_Shard"]) -> None:
        self.stats_docs = sum(part.local_docs for part in parts)
        self.average_lengths = [
            sum(part.local_docs * part.local_lengths[f] for part in parts) / self.stats_docs
            for f in range(len(self.local_lengths))
        ]
        self._parts = parts

    def __init__(self, directory: Path):
        super().__init__(directory)
        self.local_docs, self.local_lengths = self.stats_docs, self.average_lengths

    def document_frequency(self, term: str) -> int:
        return sum(Snapshot.document_frequency(part, term) for part in self._parts)


class Director:
    def __init__(self, directories: Iterable[Path], ranking: Ranking | None = None):
        shards = [_Shard(directory) for directory in directories]
        for shard in shards:
            shard.share(shards)
        self._servers = [Searcher(shard, ranking) for shard in shards]
        self._threads = ThreadPoolExecutor(len(shards))

    def search(self, query: Query, k: int = 10) -> list[Hit]:
        """The k best of the k best of every server."""
        answers = self._threads.map(lambda server: server.search(query, k).hits, self._servers)
        return nsmallest(k, (hit for hits in answers for hit in hits), key=lambda h: -h.score)

    def close(self) -> None:
        self._threads.shutdown()
