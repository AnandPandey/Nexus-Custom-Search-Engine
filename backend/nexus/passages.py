"""Chooses the passages of a page that are worth a vector.

One vector for a whole page blurs its topics together, and every vector costs time, so
a page gets its first few passages of prose: articles say what they are about at the
start. Menus, language lists and fact tables come before that and are skipped. They
give themselves away by having almost no function words.

Passages are made of whole sentences. Cutting every 80 words instead mixed the tables
back in, and made "Western India" look closer to "capital of india" than Delhi.
"""

import re

from .analysis import STOPWORDS

WORDS = 80
PER_PAGE = 4
PROSE = 0.25  # share of function words; English prose has 0.3 to 0.5
SENTENCE = (6, 60)  # words: shorter ones say little, longer ones are mostly tables
SEARCHED = 60_000  # characters
_SENTENCE_END = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=[A-Z\"'(])")


def _is_prose(words: list[str]) -> bool:
    common = sum(word.lower().strip(".,;:()\"'") in STOPWORDS for word in words)
    return common >= PROSE * len(words)


def passages(title: str, body: str) -> list[str]:
    shortest, longest = SENTENCE
    chosen: list[str] = []
    current: list[str] = []
    for sentence in _SENTENCE_END.split(body[:SEARCHED]):
        # A table has no full stop, so it is glued to the front of the next sentence.
        words = sentence.split()[-longest:]
        if len(words) < shortest or not _is_prose(words):
            continue
        if current and len(current) + len(words) > WORDS:
            chosen.append(" ".join(current))
            current = []
            if len(chosen) == PER_PAGE:
                break
        current += words
    if current and len(chosen) < PER_PAGE:
        chosen.append(" ".join(current))
    if not chosen:
        chosen = [" ".join(body.split()[:WORDS])]
    # The title names the subject that the passage may call "it" or "the city".
    return [f"{title}. {text}" for text in chosen]
