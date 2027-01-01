"""Immutable on-disk index segments.

A segment is a directory:

  docs.bin      per document: external id, then the length of each field (uint32)
  terms.bin     sorted term dictionary, front-coded in groups of TERMS_PER_GROUP
  terms.idx     first term of every group (the only part held in memory)
  postings.bin  per term: block headers, then block data
  words.json    unstemmed word -> document frequency (spelling correction)
  meta.json     counts and a CRC32 of each file

Postings are cut into blocks of 128 documents. In a block every column (document
gaps, term frequencies per field, position gaps) is stored as 1, 2 or 4 byte
integers, whichever is the smallest that fits. Varints would be a little smaller,
but need a Python loop per byte; these columns decode in C through `array`.
"""

import json
import mmap
import struct
import sys
import zlib
from array import array
from bisect import bisect_right
from collections.abc import Iterable, Iterator
from itertools import accumulate
from pathlib import Path
from typing import NamedTuple

if sys.byteorder != "little":  # pragma: no cover
    raise RuntimeError("the index format is little-endian")

FIELDS = ("title", "headings", "anchor", "url", "body")
NUM_FIELDS = len(FIELDS)
BLOCK_SIZE = 128
TERMS_PER_GROUP = 32

# last doc, doc gap width, tf width, fields present (bitmask), position width,
# offset of the doc/tf columns, offset of the positions
_BLOCK = struct.Struct("<IBBBBII")
# per field: highest tf, and shortest length among documents having the term there
_BOUNDS = struct.Struct(f"<{2 * NUM_FIELDS}I")
# bytes shared with the previous term, suffix length, df, postings length
_TERM = struct.Struct("<BBII")
_CODES = {1: "B", 2: "H", 4: "I"}

# positions of one term in one document, one list per field
Positions = list[list[int]]
Posting = tuple[int, Positions]


class TermInfo(NamedTuple):
    df: int
    offset: int
    length: int


def _pack(values: list[int]) -> tuple[int, bytes]:
    top = max(values, default=0)
    width = 1 if top < 1 << 8 else 2 if top < 1 << 16 else 4
    return width, array(_CODES[width], values).tobytes()


def _unpack(buffer, offset: int, width: int, count: int) -> array:
    column = array(_CODES[width])
    column.frombytes(buffer[offset : offset + width * count])
    return column


def encode_postings(postings: list[Posting], lengths: list[array]) -> bytes:
    headers, bounds, data = [], [], bytearray()
    blocks = range(0, len(postings), BLOCK_SIZE)
    base = len(blocks) * _BLOCK.size
    if len(blocks) > 1:
        base += len(blocks) * _BOUNDS.size
    previous = -1
    for start in blocks:
        block = postings[start : start + BLOCK_SIZE]
        gaps, gap_positions = [], []
        tfs: list[list[int]] = [[] for _ in FIELDS]
        for doc, fields in block:
            gaps.append(doc - previous)
            previous = doc
            for field, positions in enumerate(fields):
                tfs[field].append(len(positions))
                last = 0
                for position in positions:
                    gap_positions.append(position - last)
                    last = position
        present = [field for field in range(NUM_FIELDS) if any(tfs[field])]
        gap_width, gap_bytes = _pack(gaps)
        tf_width, tf_bytes = _pack([tf for field in present for tf in tfs[field]])
        pos_width, pos_bytes = _pack(gap_positions)
        data_offset = base + len(data)
        data += gap_bytes + tf_bytes
        pos_offset = base + len(data)
        data += pos_bytes
        mask = sum(1 << field for field in present)
        headers.append(
            _BLOCK.pack(previous, gap_width, tf_width, mask, pos_width, data_offset, pos_offset)
        )
        if len(blocks) > 1:
            max_tf = [max(column) for column in tfs]
            min_len = [
                min((lengths[f][doc] for doc, fields in block if fields[f]), default=0)
                for f in range(NUM_FIELDS)
            ]
            bounds.append(_BOUNDS.pack(*max_tf, *min_len))
    return b"".join(headers) + b"".join(bounds) + bytes(data)


def write_segment(
    path: Path,
    doc_ids: list[int],
    lengths: list[array],
    postings: Iterable[tuple[str, list[Posting]]],
    words: dict[str, int],
) -> None:
    """Write a segment. `postings` must be sorted by term, then by document."""
    path.mkdir(parents=True)
    with open(path / "docs.bin", "wb") as out:
        array("I", doc_ids).tofile(out)
        for column in lengths:
            column.tofile(out)

    groups: list[tuple[str, int, int]] = []  # first term, terms.bin offset, postings offset
    term_count = terms_offset = postings_offset = 0
    previous = b""
    with open(path / "terms.bin", "wb") as terms, open(path / "postings.bin", "wb") as out:
        for term, plist in postings:
            raw = term.encode()
            shared = 0
            if term_count % TERMS_PER_GROUP == 0:
                groups.append((term, terms_offset, postings_offset))
            else:
                limit = min(len(raw), len(previous))
                while shared < limit and raw[shared] == previous[shared]:
                    shared += 1
            blob = encode_postings(plist, lengths)
            out.write(blob)
            suffix = raw[shared:]
            terms.write(_TERM.pack(shared, len(suffix), len(plist), len(blob)) + suffix)
            terms_offset += _TERM.size + len(suffix)
            postings_offset += len(blob)
            previous = raw
            term_count += 1

    (path / "terms.idx").write_text(json.dumps(groups), encoding="utf-8")
    (path / "words.json").write_text(json.dumps(words, ensure_ascii=False), encoding="utf-8")
    names = ("docs.bin", "terms.bin", "terms.idx", "postings.bin", "words.json")
    meta = {
        "docs": len(doc_ids),
        "terms": term_count,
        "crc32": {name: zlib.crc32((path / name).read_bytes()) for name in names},
    }
    (path / "meta.json").write_text(json.dumps(meta), encoding="utf-8")


def _map(path: Path):
    if path.stat().st_size == 0:
        return b""
    with open(path, "rb") as handle:
        return mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)


class Segment:
    def __init__(self, path: Path, deleted: Iterable[int] = ()):
        self.path = path
        self.name = path.name
        self.deleted = set(deleted)  # segment-local document numbers
        self.meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
        self.num_docs: int = self.meta["docs"]
        self.doc_ids = array("I")
        self.lengths = [array("I") for _ in FIELDS]
        with open(path / "docs.bin", "rb") as handle:
            self.doc_ids.fromfile(handle, self.num_docs)
            for column in self.lengths:
                column.fromfile(handle, self.num_docs)
        self._groups = json.loads((path / "terms.idx").read_text(encoding="utf-8"))
        self._first_terms = [group[0] for group in self._groups]
        self._terms = _map(path / "terms.bin")
        self.postings = _map(path / "postings.bin")

    @property
    def live_docs(self) -> int:
        return self.num_docs - len(self.deleted)

    def words(self) -> dict[str, int]:
        return json.loads((self.path / "words.json").read_text(encoding="utf-8"))

    def verify(self) -> list[str]:
        """Names of files whose bytes do not match the recorded checksum."""
        return [
            name
            for name, expected in self.meta["crc32"].items()
            if zlib.crc32((self.path / name).read_bytes()) != expected
        ]

    def _scan(self, group: int) -> Iterator[tuple[str, TermInfo]]:
        _, offset, postings_offset = self._groups[group]
        last = group + 1 == len(self._groups)
        end = len(self._terms) if last else self._groups[group + 1][1]
        previous = b""
        while offset < end:
            shared, suffix, df, length = _TERM.unpack_from(self._terms, offset)
            offset += _TERM.size
            previous = previous[:shared] + self._terms[offset : offset + suffix]
            offset += suffix
            yield previous.decode(), TermInfo(df, postings_offset, length)
            postings_offset += length

    def lookup(self, term: str) -> TermInfo | None:
        group = bisect_right(self._first_terms, term) - 1
        if group < 0:
            return None
        for candidate, info in self._scan(group):
            if candidate == term:
                return info
            if candidate > term:
                return None
        return None

    def terms(self) -> Iterator[tuple[str, TermInfo]]:
        for group in range(len(self._groups)):
            yield from self._scan(group)


class PostingsReader:
    """Random access to the blocks of one term in one segment."""

    def __init__(self, segment: Segment, info: TermInfo):
        self._buffer = segment.postings
        self._offset = info.offset
        self._lengths = segment.lengths
        self.df = info.df
        self.num_blocks = -(-info.df // BLOCK_SIZE)
        size = self.num_blocks * _BLOCK.size
        self._headers = list(_BLOCK.iter_unpack(self._buffer[info.offset : info.offset + size]))
        self.last_docs = [header[0] for header in self._headers]

    def count(self, block: int) -> int:
        return BLOCK_SIZE if block + 1 < self.num_blocks else self.df - block * BLOCK_SIZE

    def read(self, block: int) -> tuple[list[int], list[array | None]]:
        """Documents of a block, and one tf column per field (None when absent)."""
        _, gap_width, tf_width, mask, _, offset, _ = self._headers[block]
        count = self.count(block)
        offset += self._offset
        gaps = _unpack(self._buffer, offset, gap_width, count)
        gaps_base = self.last_docs[block - 1] if block else -1
        docs = list(accumulate(gaps, initial=gaps_base))
        del docs[0]
        offset += gap_width * count
        tfs: list[array | None] = [None] * NUM_FIELDS
        for field in range(NUM_FIELDS):
            if mask >> field & 1:
                tfs[field] = _unpack(self._buffer, offset, tf_width, count)
                offset += tf_width * count
        return docs, tfs

    def position_gaps(self, block: int, tfs: list[array | None]) -> array:
        """The raw position column of a block, for use with positions_at()."""
        header = self._headers[block]
        total = sum(sum(column) for column in tfs if column is not None)
        return _unpack(self._buffer, self._offset + header[6], header[4], total)

    @staticmethod
    def positions_at(gaps: array, tfs: list[array | None], i: int) -> Positions:
        """Positions of the i-th document of a block, without decoding its neighbours."""
        cursor = sum(sum(column[:i]) for column in tfs if column is not None)
        fields: Positions = []
        for column in tfs:
            tf = column[i] if column is not None else 0
            fields.append(list(accumulate(gaps[cursor : cursor + tf])) if tf else [])
            cursor += tf
        return fields

    def bounds(self) -> list[tuple[int, ...]]:
        """Per block: the highest tf of each field, then the shortest length of each field."""
        if self.num_blocks > 1:
            start = self._offset + self.num_blocks * _BLOCK.size
            raw = self._buffer[start : start + self.num_blocks * _BOUNDS.size]
            return list(_BOUNDS.iter_unpack(raw))
        # Most terms fit in one block: deriving the bounds is cheaper than storing them.
        docs, tfs = self.read(0)
        max_tf, min_len = [], []
        for field, column in enumerate(tfs):
            max_tf.append(max(column) if column is not None else 0)
            lengths = self._lengths[field]
            used = [lengths[d] for d, tf in zip(docs, column or (), strict=False) if tf]
            min_len.append(min(used, default=0))
        return [(*max_tf, *min_len)]

    def docs(self, field: int | None = None) -> Iterator[int]:
        for block in range(self.num_blocks):
            docs, tfs = self.read(block)
            if field is None:
                yield from docs
            elif (column := tfs[field]) is not None:
                yield from (doc for doc, tf in zip(docs, column, strict=True) if tf)

    def postings(self) -> Iterator[Posting]:
        for block in range(self.num_blocks):
            docs, tfs = self.read(block)
            gaps = self.position_gaps(block, tfs)
            for i, doc in enumerate(docs):
                yield doc, self.positions_at(gaps, tfs, i)
