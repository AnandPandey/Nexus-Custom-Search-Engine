"""A small stemmer in the style of Krovetz (1993): suffix rules checked by a dictionary.

Porter's stemmer applies its rules blindly and returns the stem "univers" for both
"universe" and "university". This one only accepts a form that is itself a known word, so it
returns words and joins fewer unrelated ones. It also misses more variants.
"""

from collections.abc import Container

# ending, and what may replace it, best first
_RULES = (
    ("iness", ("y",)),
    ("ization", ("ize",)),
    ("ation", ("ate", "e", "")),
    ("ies", ("y", "ie")),
    ("ied", ("y", "ie")),
    ("ing", ("", "e")),
    ("ness", ("",)),
    ("ment", ("",)),
    ("es", ("e", "")),
    ("ed", ("e", "")),
    ("ly", ("",)),
    ("er", ("", "e")),
    ("s", ("",)),
)
EXCEPTIONS = {"men": "man", "women": "woman", "children": "child", "mice": "mouse", "went": "go"}


def krovetz(word: str, dictionary: Container[str]) -> str:
    if word in EXCEPTIONS:
        return EXCEPTIONS[word]
    for ending, replacements in _RULES:
        root = word.removesuffix(ending)
        if root == word or len(root) < 3 or (ending == "s" and word.endswith("ss")):
            continue
        if root[-1] == root[-2] and root[:-1] in dictionary and ending in ("ing", "ed", "er"):
            return root[:-1]  # running -> run
        for replacement in replacements:
            if root + replacement in dictionary:
                return root + replacement
    return word
