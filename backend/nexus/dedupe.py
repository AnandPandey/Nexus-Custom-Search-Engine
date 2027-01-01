"""Near-duplicate detection with SimHash (Charikar 2002; Manku et al. 2007)."""

from collections import Counter, defaultdict
from hashlib import blake2b

SHINGLE = 3
MAX_DISTANCE = 3
MIN_WORDS = 50  # very short pages look alike by chance


def simhash(words: list[str]) -> int:
    """64-bit fingerprint: similar texts differ in few bits."""
    shingles = {" ".join(words[i : i + SHINGLE]) for i in range(len(words) - SHINGLE + 1)}
    if not shingles:
        return 0
    digests = b"".join(blake2b(s.encode(), digest_size=8).digest() for s in shingles)
    result = 0
    # Each bit is a majority vote over all shingles. Counting whole byte values
    # first means the per-shingle work happens in C.
    for byte in range(8):
        counts = Counter(digests[byte::8])
        for bit in range(8):
            votes = sum(n for value, n in counts.items() if value >> bit & 1)
            if votes * 2 > len(shingles):
                result |= 1 << (byte * 8 + bit)
    return result


class NearDuplicates:
    """Finds fingerprints within MAX_DISTANCE bits.

    Cut into 4 bands of 16 bits, two hashes differing in at most 3 bits must agree on
    a whole band (pigeonhole), so only documents sharing a band are compared.
    """

    def __init__(self) -> None:
        self._bands: defaultdict[tuple[int, int], dict[int, int]] = defaultdict(dict)

    @staticmethod
    def _keys(fingerprint: int) -> list[tuple[int, int]]:
        return [(band, fingerprint >> (16 * band) & 0xFFFF) for band in range(4)]

    def add(self, doc_id: int, fingerprint: int) -> None:
        for key in self._keys(fingerprint):
            self._bands[key][doc_id] = fingerprint

    def find(self, fingerprint: int, ignore: int | None = None) -> int | None:
        for key in self._keys(fingerprint):
            for doc_id, other in self._bands.get(key, {}).items():
                if doc_id != ignore and (fingerprint ^ other).bit_count() <= MAX_DISTANCE:
                    return doc_id
        return None
