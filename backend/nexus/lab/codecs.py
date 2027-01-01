"""Integer codes for posting lists, to compare with the fixed-width columns Nexus uses.

Bit codes are written as strings of 0 and 1: slow, but easy to read and to check.
Elias codes cannot hold 0, so gaps and counts start at 1.
"""

from collections.abc import Iterable, Iterator


def gaps(numbers: Iterable[int]) -> list[int]:
    """Differences between increasing numbers; the first one is kept (delta encoding)."""
    previous, result = 0, []
    for number in numbers:
        result.append(number - previous)
        previous = number
    return result


def from_gaps(differences: Iterable[int]) -> list[int]:
    total, result = 0, []
    for difference in differences:
        total += difference
        result.append(total)
    return result


def unary(k: int) -> str:
    return "1" * k + "0"


def _binary(value: int, width: int) -> str:
    return f"{value:0{width}b}" if width else ""


def gamma(k: int) -> str:
    """Elias-gamma: the number of binary digits in unary, then the digits after the first."""
    digits = k.bit_length() - 1
    return unary(digits) + _binary(k - (1 << digits), digits)


def delta(k: int) -> str:
    """Elias-delta: like gamma, but the number of digits is itself gamma coded."""
    digits = k.bit_length() - 1
    return gamma(digits + 1) + _binary(k - (1 << digits), digits)


class _Bits:
    def __init__(self, bits: str):
        self.bits, self.at = bits, 0

    def unary(self) -> int:
        end = self.bits.index("0", self.at)
        value, self.at = end - self.at, end + 1
        return value

    def binary(self, width: int) -> int:
        value = int(self.bits[self.at : self.at + width] or "0", 2)
        self.at += width
        return value

    def gamma(self) -> int:
        digits = self.unary()
        return (1 << digits) + self.binary(digits)

    def delta(self) -> int:
        digits = self.gamma() - 1
        return (1 << digits) + self.binary(digits)


def decode(bits: str, code: str) -> Iterator[int]:
    """All numbers in a string written with "unary", "gamma" or "delta"."""
    reader = _Bits(bits)
    while reader.at < len(bits):
        yield getattr(reader, code)()


def vbyte(numbers: Iterable[int]) -> bytes:
    """Seven bits per byte; the high bit marks the last byte of a number."""
    out = bytearray()
    for number in numbers:
        parts = [number & 0x7F | 0x80]
        while number := number >> 7:
            parts.append(number & 0x7F)
        out += bytes(reversed(parts))
    return bytes(out)


def vbyte_decode(data: bytes) -> list[int]:
    numbers, current = [], 0
    for byte in data:
        current = current << 7 | byte & 0x7F
        if byte & 0x80:
            numbers.append(current)
            current = 0
    return numbers


def column(numbers: list[int], block: int = 128) -> int:
    """Bytes that Nexus uses: per block the smallest of 1, 2 or 4 bytes that fits all."""
    total = 0
    for start in range(0, len(numbers), block):
        part = numbers[start : start + block]
        largest = max(part)
        total += len(part) * (1 if largest < 1 << 8 else 2 if largest < 1 << 16 else 4)
    return total


def sizes(numbers: list[int]) -> dict[str, float]:
    """Bits per number with each code. Lengths follow from the definitions."""
    count = len(numbers)
    digits = [n.bit_length() - 1 for n in numbers]
    return {
        "32-bit": 32.0,
        "unary": sum(n + 1 for n in numbers) / count,
        "gamma": sum(2 * d + 1 for d in digits) / count,
        "delta": sum(2 * ((d + 1).bit_length() - 1) + 1 + d for d in digits) / count,
        "v-byte": sum(8 * (d // 7 + 1) for d in digits) / count,
        "Nexus column": 8 * column(numbers) / count,
    }
