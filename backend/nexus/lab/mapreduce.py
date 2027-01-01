"""A small MapReduce, and indexing written for it.

Map turns each record into (key, value) pairs. Shuffle sends every pair to a partition
chosen by a hash of its key. Reduce sees all values of one key together. The worker
processes stand in for the machines of a cluster. Map and reduce have no side effects,
so a failed task can simply run again.
"""

import zlib
from collections import defaultdict
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor
from functools import partial

from ..analysis import tokenize

ATTEMPTS = 3


def partition_of(key: str, partitions: int) -> int:
    # Python's own hash() differs between processes.
    return zlib.crc32(key.encode()) % partitions


def _map_task(mapper: Callable, partitions: int, records: list) -> list[list[tuple]]:
    """Map one split, with the output already divided by partition."""
    out: list[list[tuple]] = [[] for _ in range(partitions)]
    for record in records:
        for key, value in mapper(record):
            out[partition_of(key, partitions)].append((key, value))
    return out


def _reduce_task(reducer: Callable, pairs: list[tuple]) -> list[tuple]:
    groups = defaultdict(list)
    for key, value in pairs:
        groups[key].append(value)
    return [(key, reducer(key, groups[key])) for key in sorted(groups)]


def _run(pool: ProcessPoolExecutor | None, task: Callable, inputs: list) -> list:
    if pool is None:
        return [task(item) for item in inputs]
    futures = [pool.submit(task, item) for item in inputs]
    results = []
    for item, future in zip(inputs, futures, strict=True):
        for attempt in range(1, ATTEMPTS + 1):
            try:
                results.append(future.result())
                break
            except OSError:  # the "machine" failed, not the program
                if attempt == ATTEMPTS:
                    raise
                future = pool.submit(task, item)
    return results


def map_reduce(
    records: Iterable, mapper: Callable, reducer: Callable, *, workers: int = 0, split: int = 100
) -> dict:
    """Run a job. With workers = 0 everything happens in this process."""
    records = list(records)
    splits = [records[i : i + split] for i in range(0, len(records), split)]
    partitions = max(1, workers)
    pool = ProcessPoolExecutor(workers) if workers else None
    try:
        mapped = _run(pool, partial(_map_task, mapper, partitions), splits)
        shuffled = [[pair for part in mapped for pair in part[p]] for p in range(partitions)]
        reduced = _run(pool, partial(_reduce_task, reducer), shuffled)
    finally:
        if pool:
            pool.shutdown()
    return dict(pair for part in reduced for pair in part)


def index_mapper(record: tuple[int, str]) -> Iterable[tuple[str, tuple[int, list[int]]]]:
    """A document becomes (term, (document, positions)) pairs."""
    doc, text = record
    positions = defaultdict(list)
    for position, token in enumerate(tokenize(text), start=1):
        positions[token.term].append(position)
    for term, places in positions.items():
        yield term, (doc, places)


def index_reducer(term: str, postings: list[tuple[int, list[int]]]) -> list:
    """All postings of a term, in document order: an inverted list."""
    return sorted(postings)
