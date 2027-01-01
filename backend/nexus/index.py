"""The index: a set of immutable segments plus a manifest.

Writes follow the LSM idea used by Lucene. Documents collect in memory, are flushed
as a new segment, and small segments are merged in the background of a commit.
`manifest.json` is the single commit point: it is replaced atomically, so a reader
sees either the old index or the new one, and a crash leaves at worst an unused
directory that the next commit removes.
"""

import json
import os
import shutil
import sqlite3
import uuid
from array import array
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from heapq import merge as heap_merge
from itertools import groupby
from operator import itemgetter
from pathlib import Path

from .analysis import MAX_TOKEN_CHARS, tokenize
from .segment import FIELDS, NUM_FIELDS, Posting, PostingsReader, Segment, write_segment

MANIFEST = "manifest.json"
MERGE_FACTOR = 4
URL_FIELD = FIELDS.index("url")


class IndexLocked(RuntimeError):
    pass


def site_term(host: str) -> str:
    """Filters are ordinary postings. ':' never occurs in a token, so no clashes."""
    return f"site:{host}"


def filter_term(name: str, value: str) -> str:
    return f"{name}:{value}"


def host_suffixes(host: str) -> list[str]:
    """docs.python.org -> docs.python.org, python.org (so site:python.org matches)."""
    labels = host.split(".")
    return [".".join(labels[i:]) for i in range(max(1, len(labels) - 1))]


def read_manifest(directory: Path) -> dict:
    try:
        return json.loads((directory / MANIFEST).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {"generation": 0, "segments": []}


def atomic_write(path: Path, data: bytes) -> None:
    temporary = path.with_name(f"{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    with open(temporary, "wb") as out:
        out.write(data)
        out.flush()
        os.fsync(out.fileno())
    os.replace(temporary, path)


class Snapshot:
    """A consistent, read-only view of the index at one generation."""

    def __init__(self, directory: Path):
        for attempt in range(5):
            manifest = read_manifest(directory)
            try:
                self.segments = [
                    Segment(directory / entry["name"], entry["deleted"])
                    for entry in manifest["segments"]
                ]
                break
            except FileNotFoundError:
                # A merge replaced the segment after we read the manifest.
                if attempt == 4:
                    raise
        self.generation: int = manifest["generation"]
        self.num_docs = sum(segment.live_docs for segment in self.segments)
        # Like Lucene, statistics include deleted documents until a merge drops them.
        total = sum(segment.num_docs for segment in self.segments) or 1
        self.stats_docs = total
        self.average_lengths = [
            sum(sum(segment.lengths[field]) for segment in self.segments) / total
            for field in range(NUM_FIELDS)
        ]
        self.ranks = self._load_ranks(directory)

    @staticmethod
    def _load_ranks(directory: Path) -> dict[int, float]:
        try:
            raw = json.loads((directory / "ranks.json").read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        return {int(doc): rank for doc, rank in raw.items()}

    def document_frequency(self, term: str) -> int:
        return sum(info.df for seg in self.segments if (info := seg.lookup(term)))

    def words(self) -> Counter[str]:
        counts: Counter[str] = Counter()
        for segment in self.segments:
            counts.update(segment.words())
        return counts


class IndexWriter:
    """The only way to change an index. One writer at a time, across processes."""

    def __init__(self, directory: Path, flush_docs: int = 2000):
        directory.mkdir(parents=True, exist_ok=True)
        self.directory = directory
        self.flush_docs = flush_docs
        # An exclusive SQLite transaction is a portable file lock that the
        # operating system releases if this process dies.
        self._lock = sqlite3.connect(directory / "write.lock", timeout=0, isolation_level=None)
        try:
            self._lock.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError as error:
            self._lock.close()
            raise IndexLocked("another process is writing to this index") from error
        manifest = read_manifest(directory)
        self.generation: int = manifest["generation"]
        self._segments = [
            Segment(directory / entry["name"], entry["deleted"]) for entry in manifest["segments"]
        ]
        self._reset_buffer()
        self._locate_all()

    def __enter__(self) -> "IndexWriter":
        return self

    def __exit__(self, *_) -> None:
        self._lock.close()

    def _reset_buffer(self) -> None:
        self._doc_ids: list[int] = []
        self._buffered: set[int] = set()
        self._lengths = [array("I") for _ in FIELDS]
        self._postings: defaultdict[str, list[Posting]] = defaultdict(list)
        self._words: Counter[str] = Counter()

    def clear(self) -> None:
        """Forget every segment. Readers keep the old index until commit()."""
        self._segments = []
        self._reset_buffer()
        self._locate_all()

    def _locate_all(self) -> None:
        """Where the live version of every document is, so a delete is a dict lookup."""
        self._where: dict[int, tuple[Segment, int]] = {
            doc_id: (segment, local)
            for segment in self._segments
            for local, doc_id in enumerate(segment.doc_ids)
            if local not in segment.deleted
        }

    def delete(self, doc_id: int) -> None:
        if doc_id in self._buffered:
            self._flush()
        if found := self._where.pop(doc_id, None):
            segment, local = found
            segment.deleted.add(local)

    def add(
        self, doc_id: int, fields: dict[str, str], host: str | None = None, tags: Iterable[str] = ()
    ) -> None:
        """Add a document, replacing any earlier version with the same id.

        `tags` are filter terms, such as its language.
        """
        self.delete(doc_id)
        local = len(self._doc_ids)
        self._buffered.add(doc_id)
        self._doc_ids.append(doc_id)
        found: dict[str, list[list[int]]] = {}
        words = set()
        for field, name in enumerate(FIELDS):
            position = 0
            for position, token in enumerate(tokenize(fields.get(name, "")), start=1):
                if len(token.word) > MAX_TOKEN_CHARS:
                    continue
                if token.term not in found:
                    found[token.term] = [[] for _ in FIELDS]
                found[token.term][field].append(position)
                words.add(token.word)
            self._lengths[field].append(position)
        sites = [site_term(suffix) for suffix in host_suffixes(host)] if host else []
        for term in [*sites, *tags]:
            filter_fields: list[list[int]] = [[] for _ in FIELDS]
            filter_fields[URL_FIELD].append(1)
            found[term] = filter_fields
        for term, positions in found.items():
            self._postings[term].append((local, positions))
        self._words.update(word for word in words if word.isalpha())
        if len(self._doc_ids) >= self.flush_docs:
            self._flush()

    def _write(self, doc_ids, lengths, postings, words) -> Segment:
        path = self.directory / f"seg-{uuid.uuid4().hex[:12]}"
        write_segment(path, doc_ids, lengths, postings, words)
        return Segment(path)

    def _flush(self) -> None:
        if not self._doc_ids:
            return
        postings = sorted(self._postings.items())
        segment = self._write(self._doc_ids, self._lengths, postings, dict(self._words))
        self._segments.append(segment)
        self._where.update((doc, (segment, local)) for local, doc in enumerate(self._doc_ids))
        self._reset_buffer()

    def commit(self) -> int:
        self._flush()
        self._merge_tiers()
        self.generation += 1
        manifest = {
            "generation": self.generation,
            "segments": [
                {"name": segment.name, "deleted": sorted(segment.deleted)}
                for segment in self._segments
            ],
        }
        atomic_write(self.directory / MANIFEST, json.dumps(manifest).encode())
        self._remove_unused()
        return self.generation

    def _merge_tiers(self) -> None:
        """Merge when MERGE_FACTOR segments have a similar size.

        Each document is rewritten O(log N) times instead of on every commit.
        """
        self._segments = [segment for segment in self._segments if segment.live_docs]
        while True:
            tiers: defaultdict[int, list[Segment]] = defaultdict(list)
            for segment in self._segments:
                tier, size = 0, segment.live_docs
                while size >= MERGE_FACTOR:
                    size //= MERGE_FACTOR
                    tier += 1
                tiers[tier].append(segment)
            full = next((group for group in tiers.values() if len(group) >= MERGE_FACTOR), None)
            if full is None:
                # Reclaim a segment once half of it is deleted.
                full = [s for s in self._segments if len(s.deleted) * 2 >= s.num_docs][:1]
                if not full:
                    return
            merged = self._merge(full)
            self._segments = [s for s in self._segments if s not in full] + [merged]
            self._locate_all()

    def _merge(self, sources: list[Segment]) -> Segment:
        doc_ids: list[int] = []
        lengths = [array("I") for _ in FIELDS]
        words: Counter[str] = Counter()
        renumber: list[dict[int, int]] = []
        for segment in sources:
            mapping = {}
            for local, doc_id in enumerate(segment.doc_ids):
                if local not in segment.deleted:
                    mapping[local] = len(doc_ids)
                    doc_ids.append(doc_id)
                    for field in range(NUM_FIELDS):
                        lengths[field].append(segment.lengths[field][local])
            renumber.append(mapping)
            words.update(segment.words())

        def stream(order: int) -> Iterator[tuple[str, int, PostingsReader]]:
            for term, info in sources[order].terms():
                yield term, order, PostingsReader(sources[order], info)

        def merged() -> Iterator[tuple[str, list[Posting]]]:
            # Each source is sorted by term, so a k-way merge needs one term in memory.
            streams = [stream(order) for order in range(len(sources))]
            ordered = heap_merge(*streams, key=itemgetter(0, 1))
            for term, entries in groupby(ordered, key=itemgetter(0)):
                postings = [
                    (renumber[order][doc], positions)
                    for _, order, reader in entries
                    for doc, positions in reader.postings()
                    if doc in renumber[order]
                ]
                if postings:
                    yield term, postings

        return self._write(doc_ids, lengths, merged(), dict(words))

    def _remove_unused(self) -> None:
        live = {segment.name for segment in self._segments}
        for path in self.directory.glob("seg-*"):
            if path.name not in live:
                # On Windows a reader may still map the files; the next commit retries.
                shutil.rmtree(path, ignore_errors=True)
