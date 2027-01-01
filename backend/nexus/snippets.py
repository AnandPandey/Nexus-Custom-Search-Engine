"""Query-biased snippets: the passage of a page that best covers the query."""

from functools import lru_cache
from itertools import islice

from .analysis import TOKEN_RE, fold
from .stemmer import stem

WINDOW = 36  # words
START = 30_000  # characters to try before reading all of a long page


@lru_cache(maxsize=50_000)
def _term(raw: str) -> str:
    """Pages share most of their words, so remembering the answer saves most of the work."""
    return stem(fold(raw))


def _hits(words: list[str], terms: set[str]) -> list[tuple[int, str]]:
    """(word number, term) for the words that match the query."""
    matching = {raw: term for raw in set(words) if (term := _term(raw)) in terms}
    return [(i, matching[raw]) for i, raw in enumerate(words) if raw in matching]


def _spans(text: str, first: int, last: int) -> list[tuple[int, int]]:
    """Where the words number `first` to `last` are. A page has far too many to keep all."""
    return [match.span() for match in islice(TOKEN_RE.finditer(text), first, last + 1)]


def _mark(text: str, spans: list[tuple[int, int]], start: int, end: int) -> list[dict]:
    """Split text[start:end] into plain and highlighted parts.

    Parts, not HTML: the client builds text nodes, so page content can never
    inject markup into the results page.
    """
    parts, cursor = [], start
    for low, high in spans:
        if low > cursor:
            parts.append({"text": text[cursor:low], "hit": False})
        parts.append({"text": text[low:high], "hit": True})
        cursor = high
    if cursor < end:
        parts.append({"text": text[cursor:end], "hit": False})
    return parts


def highlight(text: str, terms: set[str]) -> list[dict]:
    words = TOKEN_RE.findall(text)
    places = _spans(text, 0, len(words))
    spans = [places[i] for i, _ in _hits(words, terms)]
    return _mark(text, spans, 0, len(text))


def _best_window(words: list[str], terms: set[str]) -> tuple[int, int, list[int]] | None:
    """(distinct query words, first word, matching words) of the best window.

    It prefers distinct words, then more hits, then the earliest place.
    """
    hits = _hits(words, terms)
    if not hits:
        return None
    counts: dict[str, int] = {}
    left, best, best_left = 0, (0, 0), 0
    for right, (index, term) in enumerate(hits):
        counts[term] = counts.get(term, 0) + 1
        while index - hits[left][0] >= WINDOW:
            old = hits[left][1]
            counts[old] -= 1
            if not counts[old]:
                del counts[old]
            left += 1
        value = (len(counts), right - left + 1)
        if value > best:
            best, best_left = value, left
    first = max(0, hits[best_left][0] - 6)
    return best[0], first, [i for i, _ in hits if first <= i < first + WINDOW]


def snippet(text: str, terms: set[str], fallback: str = "") -> list[dict]:
    # Most long pages have a passage with every query word near the start.
    part = text[: text.rfind(" ", 0, START)] if len(text) > START else text
    words = TOKEN_RE.findall(part)
    window = _best_window(words, terms)
    if part != text and (not window or window[0] < len(terms)):
        part = text
        words = TOKEN_RE.findall(part)
        window = _best_window(words, terms)
    if not window:
        lead = fallback or text
        return [{"text": lead[:240] + ("…" if len(lead) > 240 else ""), "hit": False}]

    _, first, matching = window
    last = min(len(words), first + WINDOW) - 1
    places = _spans(part, first, last)
    start = 0 if first == 0 else places[0][0]
    end = len(part) if last == len(words) - 1 else places[-1][1]
    parts = _mark(text, [places[i - first] for i in matching], start, end)
    if start:
        parts.insert(0, {"text": "… ", "hit": False})
    if end < len(text):
        parts.append({"text": " …", "hit": False})
    return parts
