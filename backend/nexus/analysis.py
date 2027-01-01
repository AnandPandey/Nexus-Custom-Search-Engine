"""Text analysis. The same code runs at index time and at query time."""

import re
import unicodedata
from collections.abc import Iterator
from typing import NamedTuple

from .stemmer import stem

# A run of letters/digits, inner apostrophes ("don't"), and a trailing + or #
# so that "c++" and "c#" stay distinct from "c".
TOKEN_RE = re.compile(r"[^\W_]+(?:['\u2019][^\W_]+)*(?:[+#]+(?![^\W_]))?")
MAX_TOKEN_CHARS = 40

STOPWORDS = frozenset(
    "a an and are as at be by can do does for from how i in is it its me my of on or "
    "s should so t that the their then there these this to was we what when where "
    "which who why will with you your".split()
)


class Token(NamedTuple):
    word: str  # lower-cased, accents folded, not stemmed
    term: str  # what the index stores
    start: int
    end: int


def fold(raw: str) -> str:
    word = raw.lower().replace("'", "").replace("\u2019", "")
    if not word.isascii():
        decomposed = unicodedata.normalize("NFKD", word)
        word = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return word


def tokenize(text: str) -> Iterator[Token]:
    for match in TOKEN_RE.finditer(text):
        word = fold(match.group())
        yield Token(word, stem(word), match.start(), match.end())
