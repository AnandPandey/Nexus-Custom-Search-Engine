"""The experiments. Worked examples from the textbook are used where there are any."""

import random
from itertools import pairwise

import pytest

from nexus.ads import Ad, auction
from nexus.cluster import Director, shard_of
from nexus.index import IndexWriter, Snapshot
from nexus.lab import codecs
from nexus.lab.associations import Cooccurrence, chi_squared, dice, refine, stem_classes
from nexus.lab.associations import expected_mutual_information as emim
from nexus.lab.associations import mutual_information as mi
from nexus.lab.krovetz import krovetz
from nexus.lab.mapreduce import index_mapper, index_reducer, map_reduce
from nexus.lab.textstats import ResultEstimates, TextStatistics
from nexus.query import parse
from nexus.search import Ranking, Searcher

WORDS = [f"w{chr(97 + i // 26)}{chr(97 + i % 26)}x" for i in range(80)]


def zipf_text(rng, count):
    return " ".join(WORDS[int(len(WORDS) * rng.random() ** 2.5)] for _ in range(count))


# -- compression -----------------------------------------------------------------


def test_codes_match_the_textbook():
    assert [codecs.unary(k) for k in (0, 1, 3)] == ["0", "10", "1110"]
    assert codecs.gamma(1) == "0"
    assert codecs.gamma(6) == "11010"
    assert codecs.gamma(1023) == "1111111110" + "111111111"
    assert codecs.delta(6) == "10110"
    assert codecs.delta(255) == "1110000" + "1111111"
    assert codecs.vbyte([1]).hex() == "81"
    assert codecs.vbyte([128]).hex() == "0180"
    assert codecs.vbyte([20000]).hex() == "011ca0"
    assert codecs.gaps([1, 5, 9, 18, 23]) == [1, 4, 4, 9, 5]


def test_codes_round_trip_and_sizes():
    rng = random.Random(2)
    numbers = [rng.randint(1, 2 ** rng.randint(1, 20)) for _ in range(500)]
    small = [n % 50 + 1 for n in numbers]
    bits = {
        "gamma": "".join(map(codecs.gamma, numbers)),
        "delta": "".join(map(codecs.delta, numbers)),
    }
    for code, text in bits.items():
        assert list(codecs.decode(text, code)) == numbers
        assert codecs.sizes(numbers)[code] == pytest.approx(len(text) / 500)
    unary = "".join(map(codecs.unary, small))
    assert list(codecs.decode(unary, "unary")) == small
    assert codecs.sizes(small)["unary"] == pytest.approx(len(unary) / 500)
    assert codecs.vbyte_decode(codecs.vbyte([0, *numbers])) == [0, *numbers]
    assert codecs.sizes(numbers)["v-byte"] == pytest.approx(8 * len(codecs.vbyte(numbers)) / 500)
    docs = sorted(set(numbers))
    assert codecs.from_gaps(codecs.gaps(docs)) == docs


# -- distribution ----------------------------------------------------------------


def test_mapreduce_builds_the_same_index(tmp_path):
    rng = random.Random(5)
    docs = [(i, zipf_text(rng, 30)) for i in range(250)]
    inverted = map_reduce(docs, index_mapper, index_reducer, workers=2)
    assert inverted == map_reduce(docs, index_mapper, index_reducer)
    assert inverted["waax"] == [
        (doc, places)
        for doc, text in docs
        if (places := [i for i, word in enumerate(text.split(), 1) if word == "waax"])
    ]


def test_shards_answer_like_one_index(tmp_path):
    rng = random.Random(6)
    with IndexWriter(tmp_path / "all") as whole:
        parts = [IndexWriter(tmp_path / f"part{i}") for i in range(3)]
        for doc in range(400):
            # Lopsided on purpose: local statistics would give other scores.
            part = 0 if doc < 300 else 1 + doc % 2
            fields = {"title": zipf_text(rng, 3), "body": zipf_text(rng, rng.randint(5, 60))}
            whole.add(doc, fields)
            parts[part].add(doc, fields)
        whole.commit()
        for part in parts:
            with part:
                part.commit()
    # Re-ranking looks at the best 100 of each index, so let it see everything.
    ranking = Ranking(rerank_depth=400)
    single = Searcher(Snapshot(tmp_path / "all"), ranking)
    director = Director([tmp_path / f"part{i}" for i in range(3)], ranking)
    for _ in range(20):
        query = parse(" ".join(rng.sample(WORDS, 3)))
        expected = [(hit.doc_id, hit.score) for hit in single.search(query, 10).hits]
        found = [(hit.doc_id, hit.score) for hit in director.search(query, 10)]
        assert [score for _, score in found] == pytest.approx([score for _, score in expected])
    director.close()
    assert shard_of("en.wikipedia.org", 4) == shard_of("en.wikipedia.org", 4)


# -- statistics ------------------------------------------------------------------


def test_text_statistics():
    rng = random.Random(7)
    text = TextStatistics(zipf_text(rng, 400) for _ in range(20))
    assert text.total == 8000
    assert text.zipf((1, 2))[0][0] == 1
    assert all(a[2] >= b[2] for a, b in pairwise(text.zipf()))
    # A vocabulary that grows with the square root of the text has beta 0.5.
    made = TextStatistics([])
    made.growth = [(n, 30 * n**0.5) for n in range(2000, 50_000, 1000)]
    assert made.heaps() == (pytest.approx(30), pytest.approx(0.5))
    phrases = TextStatistics(["the event loop and the event loop of a loop"]).phrases(1)
    assert phrases == [("event loop", 2)]


def test_result_size_estimates(tmp_path):
    with IndexWriter(tmp_path) as writer:
        for i in range(1000):
            words = [
                w for w, step in (("tropical", 10), ("fish", 5), ("tank", 10)) if i % step == 0
            ]
            words += ["odd"] if i % 2 else []
            words += ["third"] if i % 3 == 0 else []
            writer.add(i, {"body": " ".join(words) or "none"})
        writer.commit()
    estimate = ResultEstimates(Snapshot(tmp_path))
    words = ["tropical", "fish", "tank"]
    assert estimate.actual(words) == 100
    assert estimate.independent(words) == pytest.approx(2)  # far too low: they go together
    assert estimate.from_pairs(*words) == pytest.approx(50)
    assert estimate.from_sample(words) == pytest.approx(100)
    assert estimate.collection_size("odd", "third") == pytest.approx(1000, rel=0.01)


def test_association_measures():
    assert dice(10, 20, 30, 1000) == pytest.approx(0.4)
    assert mi(10, 100, 100, 1000) == pytest.approx(0)  # independent
    assert mi(1, 1, 1, 1000) > mi(50, 60, 60, 1000)  # favours rare words
    assert emim(1, 1, 1, 1000) < emim(50, 60, 60, 1000)  # favours common words
    assert chi_squared(10, 100, 100, 1000) == pytest.approx(0)
    texts = ["fish swim in water"] * 5 + ["cars drive on roads"] * 5 + ["fish and water"] * 3
    counts = Cooccurrence(texts, "fish")
    assert counts.strongest("Dice")[0][0] == "water"
    assert "roads" not in dict(counts.strongest("MI"))
    assert Cooccurrence(["fish " + "x " * 9 + "water"], "fish", size=5).both["water"] == 0


def test_stem_classes_are_split_by_cooccurrence():
    classes = stem_classes(["university", "universe", "universities", "cat"])
    assert classes == {"univers": {"university", "universe", "universities"}}
    texts = ["university universities"] * 5 + ["universe stars"] * 5
    assert sorted(map(sorted, refine(classes, texts))) == [
        ["universe"],
        ["universities", "university"],
    ]


def test_krovetz_returns_words():
    dictionary = {"police", "policy", "run", "make", "happy", "fish", "organize", "dress"}
    pairs = {
        "policies": "policy", "police": "police", "running": "run", "making": "make",
        "happiness": "happy", "fishing": "fish", "organization": "organize", "dress": "dress",
        "unknowns": "unknowns", "children": "child",
    }  # fmt: skip
    assert {word: krovetz(word, dictionary) for word in pairs} == pairs


# -- advertising -----------------------------------------------------------------


def test_ad_auction():
    def ad(name, bid, ctr, *keywords):
        return Ad(name, "", "https://x.test", keywords, bid, ctr)

    ads = [
        ad("loud", 10.0, 0.01, "tea"),
        ad("good", 4.0, 0.05, "tea"),
        ad("other", 99.0, 0.5, "cars"),
    ]
    winners = auction({"tea"}, ads)
    assert [winner.title for winner, _ in winners] == ["good", "loud"]  # not the highest bid
    assert winners[0][1] == pytest.approx(2.01)  # just enough to stay above the next one
    assert winners[1][1] == pytest.approx(0.01)
    assert auction(set(), ads) == []
