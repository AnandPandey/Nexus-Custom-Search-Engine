"""Query language.

python sockets          ranked: documents matching more, rarer words come first
"event loop"            exact phrase
"tropical fish"~5       the words within 5 words of each other, in any order
+asyncio                the word is required
-java  -"old api"       exclude
cats OR dogs            at least one of the words is required
site:python.org         restrict to a host and its subdomains
intitle:tutorial        the word must be in the title
lang:en  filetype:pdf   restrict to a language or a document type
after:2024  before:2025-06   when the page was last modified, if its server said so
topic:sports            pages about a subject (needs the model)
near:delhi              pages about places within 100 km
"""

import re
from dataclasses import dataclass, field
from datetime import date

from .analysis import STOPWORDS, tokenize
from .index import filter_term, site_term
from .segment import FIELDS

MAX_TERMS = 32
TITLE = FIELDS.index("title")
OPERATORS = "site|intitle|lang|filetype|after|before|topic|near"
_CLAUSE = re.compile(
    rf'([+-]?)(?:({OPERATORS}):)?(?:"([^"]*)"?(?:~(\d{{1,3}}))?|(\S+))', re.IGNORECASE
)
_UNFINISHED = tuple(f"{name}:" for name in OPERATORS.split("|"))
_DATE = re.compile(r"(\d{4})(?:-(\d{1,2}))?(?:-\d{1,2})?$")
FIRST_YEAR = 1990


@dataclass(frozen=True)
class Phrase:
    # (term, distance from the first word)
    terms: tuple[tuple[str, int], ...]
    field: int | None = None
    window: int | None = None  # any order, within this many words


@dataclass
class Query:
    scoring: list[str] = field(default_factory=list)  # distinct terms that add to the score
    words: list[str] = field(default_factory=list)  # the same words, unstemmed
    required: list[tuple[str, int | None]] = field(default_factory=list)
    phrases: list[Phrase] = field(default_factory=list)
    alternatives: list[list[Phrase]] = field(default_factory=list)  # one of each group
    excluded: list[str] = field(default_factory=list)
    excluded_phrases: list[Phrase] = field(default_factory=list)
    sites: list[str] = field(default_factory=list)
    filters: list[list[str]] = field(default_factory=list)  # one filter term of each group
    topics: list[str] = field(default_factory=list)
    near: str = ""
    text: str = ""  # the wanted words as typed, for search by meaning
    # Set by the engine, not by the parser:
    only: set[int] | None = None  # restrict to these document ids
    expansion: dict[str, float] = field(default_factory=dict)  # extra term -> weight

    @property
    def filtered(self) -> bool:
        return bool(
            self.required
            or self.phrases
            or self.alternatives
            or self.sites
            or self.filters
            or self.only is not None
        )

    @property
    def empty(self) -> bool:
        return not (self.scoring or self.filtered or self.expansion)


def months(after: str, before: str) -> list[str]:
    """Filter terms of all months from `after` up to, but without, `before`."""

    def number(text: str, default: int) -> int:
        match = _DATE.match(text)
        if not match:
            return default
        return int(match[1]) * 12 + min(12, max(1, int(match[2] or 1))) - 1

    low = max(number(after, 0), FIRST_YEAR * 12)
    high = min(number(before, 10**6), (date.today().year + 1) * 12)
    return [filter_term("month", f"{m // 12}-{m % 12 + 1:02}") for m in range(low, high)]


def parse(text: str) -> Query:
    query = Query()
    candidates: list[tuple[str, str]] = []  # (term, word) in query order
    wanted = []
    dates: dict[str, str] = {}
    last: Phrase | None = None  # the previous plain clause, which "OR" can extend
    either = False
    for sign, operator, quoted, window, bare in _CLAUSE.findall(text):
        operator = operator.lower()
        if bare.lower() in _UNFINISHED:
            continue  # an operator still being typed
        value = (quoted or bare).strip()
        if operator == "site":
            host = value.lower().removeprefix("https://").removeprefix("http://")
            term = site_term(host.split("/")[0].strip("."))
            (query.excluded if sign == "-" else query.sites).append(term)
            continue
        if operator in ("lang", "filetype"):
            term = filter_term(operator, value.lower().lstrip("."))
            if sign == "-":
                query.excluded.append(term)
            else:
                query.filters.append([term])
            continue
        if operator in ("after", "before"):
            dates[operator] = value
            continue
        if operator == "topic":
            query.topics.append(value.lower())
            continue
        if operator == "near":
            query.near = value
            continue
        if bare == "OR" and not sign and last:
            either = True
            continue
        tokens = list(tokenize(value))[:MAX_TERMS]
        if not tokens:
            continue
        where = TITLE if operator == "intitle" else None
        phrase = Phrase(
            tuple((t.term, i) for i, t in enumerate(tokens)), where, int(window) if window else None
        )
        plain = not sign and not operator
        if either and plain and last:
            # "a OR b OR c" is one group.
            if query.alternatives and query.alternatives[-1][-1] is last:
                query.alternatives[-1].append(phrase)
            else:
                if last in query.phrases:
                    query.phrases.remove(last)
                query.alternatives.append([last, phrase])
        elif quoted and len(tokens) > 1:
            (query.excluded_phrases if sign == "-" else query.phrases).append(phrase)
        elif sign == "-":
            query.excluded.extend(token.term for token in tokens)
        elif sign == "+" or operator or quoted:
            query.required.extend((token.term, where) for token in tokens)
        last, either = (phrase if plain else None), False
        if sign != "-":
            candidates.extend((token.term, token.word) for token in tokens)
            wanted.append(value)
    if dates:
        query.filters.append(months(dates.get("after", ""), dates.get("before", "")))

    # Stopwords only slow ranking down, unless the query has nothing else ("to be or not").
    useful = [pair for pair in candidates if pair[1] not in STOPWORDS] or candidates
    chosen = dict(reversed(useful[:MAX_TERMS]))
    query.scoring = list(dict.fromkeys(term for term, _ in useful[:MAX_TERMS]))
    query.words = [chosen[term] for term in query.scoring]
    query.text = " ".join(wanted)
    return query
