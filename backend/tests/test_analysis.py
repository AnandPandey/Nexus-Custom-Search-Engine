import pytest

from nexus.analysis import tokenize
from nexus.query import parse
from nexus.snippets import highlight, snippet
from nexus.stemmer import stem
from nexus.suggest import Autocomplete, SpellChecker, edit_distance


# Examples from Porter's paper, run through all the steps.
@pytest.mark.parametrize(
    ("word", "expected"),
    [
        ("caresses", "caress"), ("ponies", "poni"), ("cats", "cat"), ("feed", "feed"),
        ("agreed", "agre"), ("plastered", "plaster"), ("bled", "bled"), ("motoring", "motor"),
        ("sing", "sing"), ("conflated", "conflat"), ("troubled", "troubl"), ("sized", "size"),
        ("hopping", "hop"), ("falling", "fall"), ("hissing", "hiss"), ("failing", "fail"),
        ("filing", "file"), ("happy", "happi"), ("sky", "sky"), ("relational", "relat"),
        ("conditional", "condit"), ("rational", "ration"), ("digitizer", "digit"),
        ("operator", "oper"), ("feudalism", "feudal"), ("hopefulness", "hope"),
        ("formaliti", "formal"), ("triplicate", "triplic"), ("formative", "form"),
        ("electrical", "electr"), ("goodness", "good"), ("revival", "reviv"),
        ("allowance", "allow"), ("airliner", "airlin"), ("adjustable", "adjust"),
        ("replacement", "replac"), ("adoption", "adopt"), ("effective", "effect"),
        ("probate", "probat"), ("rate", "rate"), ("cease", "ceas"), ("controll", "control"),
        ("roll", "roll"), ("generalizations", "gener"), ("oscillators", "oscil"),
    ],
)  # fmt: skip
def test_porter_stemmer(word, expected):
    assert stem(word) == expected


def words(text):
    return [token.word for token in tokenize(text)]


def test_tokenizer():
    assert words("Don't use C++ or C#, use snake_case!") == [
        "dont", "use", "c++", "or", "c#", "use", "snake", "case",
    ]  # fmt: skip
    assert words("Café naïve") == ["cafe", "naive"]
    assert [(t.start, t.end) for t in tokenize("a bcd")] == [(0, 1), (2, 5)]


def test_query_language():
    query = parse('how to +read "csv files" -excel site:Python.org intitle:tutorial')
    assert query.scoring == ["read", "csv", "file", "tutori"]
    assert query.required == [("read", None), ("tutori", 0)]
    assert query.phrases[0].terms == (("csv", 0), ("file", 1))
    assert query.excluded == ["excel"]
    assert query.sites == ["site:python.org"]


@pytest.mark.parametrize("text", ["", "   ", '"', "-", "+", "site:", '""', "!!!", "-java"])
def test_queries_without_content(text):
    assert not parse(text).scoring


def test_stopwords_survive_when_alone():
    assert parse("to be").scoring == ["to", "be"]
    assert parse("how to sort").scoring == ["sort"]


def test_edit_distance():
    assert edit_distance("python", "pyhton") == 1  # neighbours swapped
    assert edit_distance("kitten", "sitting") == 3
    assert edit_distance("", "abc") == 3


def test_spelling():
    checker = SpellChecker({"python": 900, "dictionary": 400, "dictionaries": 90, "pithon": 1})
    assert checker.correct("pyhton") == "python"
    assert checker.correct("dictonary") == "dictionary"
    assert checker.correct("pithon") == "python"  # known, but 900 times rarer
    assert checker.correct("python") is None
    assert checker.correct("zzzzzz") is None
    assert SpellChecker({"virat": 34, "viral": 5000}).correct("virat") is None
    short = SpellChecker({"loop": 500, "for": 900, "fox": 2})
    assert (short.correct("lop"), short.correct("fox")) == ("loop", None)


def test_autocomplete():
    complete = Autocomplete([("Event Loop", 0.9), ("The event system", 0.1), ("Sockets", 0.5)])
    assert complete.complete("EVE") == ["Event Loop", "The event system"]
    assert complete.complete("event l") == ["Event Loop"]
    assert complete.complete("zzz") == complete.complete(" ") == []


def text_of(parts):
    return "".join(part["text"] for part in parts)


def test_snippet_picks_the_passage_with_most_query_words():
    text = "loop " + "filler " * 200 + "the event loop runs tasks " + "filler " * 200
    parts = snippet(text, {"event", "loop"})
    assert "event loop runs" in text_of(parts)
    assert [part["text"] for part in parts if part["hit"]] == ["event", "loop"]


def test_highlight_keeps_the_text_unchanged():
    text = "<b>Sorting</b> sorted lists"
    parts = highlight(text, {"sort"})
    assert text_of(parts) == text
    assert [p["text"] for p in parts if p["hit"]] == ["Sorting", "sorted"]


def test_snippet_of_a_long_page():
    filler = "filler words everywhere " * 3000
    # Both words early: no need to look further. Only one early: the later passage is better.
    early = snippet("red apples here. " + filler + "red apples there.", {"red", "appl"})
    assert early[0] == {"text": "red", "hit": True}
    late = snippet("red things. " + filler + "red apples there.", {"red", "appl"})
    assert "red apples there." in "".join(part["text"] for part in late)
