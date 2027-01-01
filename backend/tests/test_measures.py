"""Where the textbook has a worked example, the test is that example."""

import math
import random

import numpy as np
import pytest

from nexus.index import IndexWriter, Snapshot
from nexus.measures import (
    average_precision,
    dcg,
    f_measure,
    interpolated_precision,
    kendall_tau,
    ndcg,
    paired_t_test,
    precision_at,
    preference_tau,
    recall_at,
    reciprocal_rank,
    student_tail,
)
from nexus.models import MODELS, Collection, VectorModel, normalizer, tf_weight
from nexus.query import parse

# Croft et al., section 8.4: relevant documents at these ranks of the first ranking
RANKED = list(range(1, 11))
RELEVANT = {1, 3, 4, 5, 6, 10}


def test_precision_and_recall():
    assert precision_at(RANKED, RELEVANT, 10) == 0.6
    assert recall_at(RANKED, RELEVANT, 5) == pytest.approx(4 / 6)
    assert precision_at([1], {1}, 10) == 0.1
    assert f_measure(0.5, 1.0) == pytest.approx(2 / 3)
    assert f_measure(0.5, 1.0, alpha=1.0) == 0.5
    assert f_measure(0.0, 1.0) == 0.0


def test_average_precision():
    assert average_precision(RANKED, RELEVANT) == pytest.approx(0.775)
    assert average_precision([2, 9], {1}) == 0.0
    assert reciprocal_rank([9, 8, 1], {1}) == pytest.approx(1 / 3)


def test_dcg_and_ndcg():
    grades = [3, 2, 3, 0, 0, 1, 2, 2, 3, 0]
    assert dcg(grades, 5) == pytest.approx(6.89, abs=0.005)
    assert dcg(grades, 10) == pytest.approx(9.61, abs=0.005)
    assert [round(ndcg(grades, k), 2) for k in (1, 2, 3, 5, 10)] == [1, 0.83, 0.87, 0.71, 0.88]
    assert ndcg([1, 0], 2, judged=[1, 1, 0]) == pytest.approx(0.5)
    assert dcg([3], 1, exponential=True) == 7
    assert ndcg([0, 0], 2) == 0.0


def test_interpolated_precision():
    curve = interpolated_precision(RANKED, RELEVANT)
    assert len(curve) == 11
    assert curve[0] == 1.0
    assert curve[10] == 0.6
    assert curve == sorted(curve, reverse=True)
    assert interpolated_precision([7], {1}) == [0.0] * 11


def test_kendall_tau():
    assert kendall_tau(2, 1) == pytest.approx(0.33, abs=0.005)
    assert preference_tau(["a", "b", "c"], [("a", "b"), ("a", "c"), ("c", "b")]) == (
        pytest.approx(1 / 3)
    )
    assert preference_tau(["a"], []) == 0.0


def test_t_test():
    a = [25, 43, 39, 75, 43, 15, 20, 52, 49, 50]
    b = [35, 84, 15, 75, 68, 85, 80, 50, 58, 75]
    t, p = paired_t_test(a, b)
    assert t == pytest.approx(2.33, abs=0.005)
    assert p == pytest.approx(0.02, abs=0.005)
    assert paired_t_test(a, a) == (0.0, 1.0)
    assert paired_t_test(b, a)[1] == pytest.approx(1 - p)
    assert student_tail(1.833, 9) == pytest.approx(0.05, abs=1e-4)  # from printed tables
    assert student_tail(2.0, 100_000) == pytest.approx(0.02275, abs=1e-4)  # almost normal


# -- retrieval models ------------------------------------------------------------


@pytest.fixture
def collection(tmp_path):
    with IndexWriter(tmp_path) as writer:
        writer.add(1, {"body": "information " * 50}, "a.test")
        writer.add(2, {"body": "information retrieval " * 20 + "extra " * 9}, "a.test")
        writer.add(3, {"title": "retrieval", "body": "of lost luggage"}, "b.test")
        writer.add(4, {"body": "nothing here"}, "b.test")
        writer.add(5, {"body": "information retrieval"}, "b.test")
        writer.commit()
        writer.delete(5)
        writer.commit()
    return Collection(Snapshot(tmp_path))


def ids(hits):
    return [doc for doc, _ in hits]


def test_log_tf_behaves_like_and(collection):
    """The lecture's example: raw tf lets one word alone win, its logarithm does not."""
    query = parse("information retrieval")
    assert ids(collection.search(query, MODELS["raw tf"]))[0] == 1
    assert ids(collection.search(query, VectorModel("log", idf=False)))[0] == 2
    assert 4 not in ids(collection.search(query, MODELS["binary"]))
    assert 5 not in ids(collection.search(query, MODELS["binary"]))  # deleted
    assert collection.search(parse("zzz"), MODELS["tf-idf"]) == []


def test_bounded_tf():
    weights = tf_weight(VectorModel("bounded", bound=2), np.array([1.0, 1e9]))
    assert weights == pytest.approx([1, 3])


def test_cosine_equals_the_definition(tmp_path):
    rng = random.Random(4)
    words = [f"w{chr(97 + i)}x" for i in range(20)]
    texts = [rng.choices(words, k=rng.randint(1, 40)) for _ in range(60)]
    with IndexWriter(tmp_path) as writer:
        for i, text in enumerate(texts):
            writer.add(i, {"body": " ".join(text)}, "a.test")
        writer.commit()
    collection = Collection(Snapshot(tmp_path))
    idf = {w: math.log(60 / n) for w in words if (n := sum(w in text for text in texts))}
    query = [words[0], words[3]]

    def vector(text):
        return {w: (1 + math.log(text.count(w))) * idf[w] for w in set(text)}

    for doc, score in collection.search(parse(" ".join(query)), MODELS["log tf-idf, cosine"], 60):
        v = vector(texts[doc])
        length = math.sqrt(sum(x * x for x in v.values()))
        assert score == pytest.approx(sum(v.get(w, 0) for w in query) / length)


def test_pivoted_normalization_helps_long_documents():
    lengths = np.array([5.0, 10.0, 15.0])
    cosine = normalizer(VectorModel(norm="cosine"), lengths)
    pivoted = normalizer(VectorModel(norm="pivoted"), lengths)
    assert pivoted[1] == pytest.approx(cosine[1])  # the pivot does not move
    assert pivoted[2] < cosine[2]
    assert pivoted[0] > cosine[0]


def test_zone_scoring(tmp_path):
    """The lecture's Shakespeare example, with other zones: 0.3 + 0.5 = 0.8."""
    with IndexWriter(tmp_path) as writer:
        writer.add(1, {"title": "Shakespeare", "body": "shakespeare wrote"}, "a.test")
        writer.add(2, {"headings": "shakespeare plays"}, "a.test")
        writer.commit()
    collection = Collection(Snapshot(tmp_path))
    weights = (0.3, 0.2, 0.0, 0.0, 0.5)
    assert collection.zones(parse("shakespeare"), weights=weights) == [
        (1, pytest.approx(0.8)),
        (2, pytest.approx(0.2)),
    ]
    assert collection.zones(parse("shakespeare wrote"), weights=weights) == [
        (1, pytest.approx(0.5))
    ]
