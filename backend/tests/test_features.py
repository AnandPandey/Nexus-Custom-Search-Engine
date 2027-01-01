"""Query operators, feedback, the query log, and everything built on them."""

import json
import random
import time

import pytest
from fastapi.testclient import TestClient

from nexus.api import create_app
from nexus.engine import Engine, distance_km
from nexus.extract import Page
from nexus.feedback import related_searches, rocchio
from nexus.index import IndexWriter, Snapshot, filter_term
from nexus.pipeline import build_index, coordinates
from nexus.query import months, parse
from nexus.querylog import QueryLog, click_deviation, preferences, variants
from nexus.search import Ranking, Searcher
from nexus.store import Store
from nexus.suggest import SpellChecker, soundex

WORDS = [f"zq{letter}x" for letter in "abcdefgh"]


# -- operators -------------------------------------------------------------------


@pytest.fixture(scope="module")
def collection(tmp_path_factory):
    rng, docs = random.Random(3), {}
    with IndexWriter(tmp_path_factory.mktemp("operators")) as writer:
        for doc in range(600):
            words = [rng.choice(WORDS) for _ in range(rng.randint(3, 25))]
            lang = rng.choice(["en", "de"])
            docs[doc] = words, lang
            writer.add(doc, {"body": " ".join(words)}, None, [filter_term("lang", lang)])
            if doc % 250 == 249:
                writer.commit()
        writer.commit()
        directory = writer.directory
    return docs, Searcher(Snapshot(directory))


def near(words, wanted, window):
    return any(all(word in words[i : i + window + 1] for word in wanted) for i in range(len(words)))


@pytest.mark.parametrize(
    "text, matches",
    [
        ("+zqax lang:de", lambda w, lang: "zqax" in w and lang == "de"),
        ("+zqax -lang:de", lambda w, lang: "zqax" in w and lang == "en"),
        ("zqax OR zqbx", lambda w, _: "zqax" in w or "zqbx" in w),
        ("zqax OR zqbx OR zqcx", lambda w, _: {"zqax", "zqbx", "zqcx"} & set(w)),
        ('"zqax zqbx" OR zqcx', lambda w, _: near2(w, "zqax", "zqbx") or "zqcx" in w),
        ('"zqax zqbx"~3', lambda w, _: near(w, ["zqax", "zqbx"], 3)),
        ('"zqax zqbx zqcx"~6', lambda w, _: near(w, ["zqax", "zqbx", "zqcx"], 6)),
        ('-"zqax zqbx"~2 +zqcx', lambda w, _: not near(w, ["zqax", "zqbx"], 2) and "zqcx" in w),
    ],
)
def test_operators_against_brute_force(collection, text, matches):
    docs, searcher = collection
    expected = {doc for doc, (words, lang) in docs.items() if matches(words, lang)}
    assert 0 < len(expected) < 600
    assert {hit.doc_id for hit in searcher.search(parse(text), 1000).hits} == expected


def near2(words, first, second):
    return any(a == first and b == second for a, b in zip(words, words[1:], strict=False))


def test_expansion_scores_without_changing_the_rest(collection):
    _, searcher = collection
    query = parse("zqax")
    query.expansion = {"zqbx": 0.5}
    hits = searcher.search(query, 1000).hits
    assert all(hit.score == pytest.approx(sum(hit.features.values())) for hit in hits)
    assert any(hit.features["feedback"] > 0 for hit in hits)
    assert {h.doc_id for h in hits} >= {h.doc_id for h in searcher.search(parse("zqax"), 999).hits}


def test_restriction_to_ids(collection):
    docs, searcher = collection
    query = parse("zqax")
    query.only = {5, 300, 599}
    expected = {doc for doc in query.only if "zqax" in docs[doc][0]}
    found = {hit.doc_id for hit in searcher.search(query, 10).hits}
    assert expected <= found <= query.only


def test_site_penalty(collection):
    docs, searcher = collection
    hosts = {doc: "one" if doc % 10 else "two" for doc in docs}
    plain = searcher.search(parse("zqax"), 10).hits
    ranking = Ranking(diversity=0.5)
    diverse = Searcher(searcher.snapshot, ranking, None, hosts).search(parse("zqax"), 10).hits
    assert {hosts[hit.doc_id] for hit in diverse[:2]} == {"one", "two"}
    assert diverse[0].doc_id == plain[0].doc_id


def test_dates():
    assert months("2023-11", "2024-02") == [
        "month:2023-11",
        "month:2023-12",
        "month:2024-01",
    ]
    assert parse("x after:2024 before:2025").filters[0][0] == "month:2024-01"
    assert len(parse("x after:2024 before:2025").filters[0]) == 12


@pytest.mark.parametrize("text", ["OR", "a OR", "lang:", "near:", '""~3', "-OR b", "after:x", "~5"])
def test_odd_queries_do_not_fail(collection, text):
    collection[1].search(parse(text), 5)


# -- spelling --------------------------------------------------------------------


def test_soundex_matches_the_textbook():
    codes = {"extenssions": "e235", "extensions": "e235", "marshmellow": "m625", "robert": "r163"}
    assert {word: soundex(word) for word in codes} == codes


def test_spelling_uses_the_previous_word():
    checker = SpellChecker({"tank": 300, "think": 900, "fish": 500, "tink": 1})
    share = {("fish", "tank"): 0.3, ("fish", "think"): 0.001}
    assert checker.correct("tink") == "think"
    assert checker.correct("tink", "fish", lambda a, b: share.get((a, b), 0.0)) == "tank"


def test_forgotten_space_and_sound():
    checker = SpellChecker({"new": 900, "delhi": 300, "marshmallow": 40})
    assert checker.correct("newdelhi", "", lambda a, b: 0.5) == "new delhi"
    assert checker.correct("newdelhi", "", lambda a, b: 0.0) is None
    assert checker.correct("marshmelo") == "marshmallow"


# -- feedback --------------------------------------------------------------------


def test_rocchio_moves_towards_relevant_pages():
    relevant = ["jaguar cat jungle prey", "jaguar cat jungle river"]
    weights = rocchio(["jaguar"], relevant, ["jaguar engine car river"], lambda term: 1.0)
    assert "jaguar" not in weights
    assert weights["cat"] == pytest.approx(0.75)
    assert "engin" not in weights
    assert weights["cat"] > weights["prei"]


def test_related_searches():
    texts = ["black hole event horizon"] * 3 + ["black hole star"] * 3
    found = related_searches("black hole", ["black", "hole"], texts, lambda term: 1.0)
    assert found == ["black hole event horizon", "black hole star"]


# -- query log -------------------------------------------------------------------


def test_click_evidence(tmp_path):
    log = QueryLog(tmp_path / "q.db")
    for session in ("a", "b", "c"):
        query = log.record(session, "Tea ", 1, [10, 20, 30], 1.0, "control")
        assert log.click(query, 2)
        log.record(session, "green tea", 1, [20], 1.0, "experiment")
    assert not log.click(query, 4)
    assert not log.click(999, 1)
    assert preferences([10, 20, 30], {2}) == [(20, 10), (20, 30)]
    impressions = log.impressions()
    assert click_deviation(impressions)["tea", 20] == pytest.approx(0)  # the only one at rank 2
    assert variants(impressions)["control"]["first click MRR"] == 0.5
    assert log.related("tea") == ["green tea"]
    assert log.completions("gre") == ["green tea"]
    log.record("a", "private thing", 1, [1], 1.0, "control")
    log.record("a", "private thing", 1, [1], 1.0, "control")
    assert log.completions("priv") == []  # one person alone is never repeated to others
    log.close()


def test_click_deviation_rewards_choices_against_the_order():
    usual = [("x", 1, [1, 2], {1}, "control")] * 9
    (surprise,) = [("y", 1, [3, 4], {2}, "control")]
    deviation = click_deviation([*usual, surprise])
    assert deviation["y", 4] == pytest.approx(0.9)
    assert deviation["y", 3] == pytest.approx(-0.9)


# -- the API ---------------------------------------------------------------------


PAGES = {
    "https://a.test/cat": ("Jaguar cat", "The jaguar is a cat of the jungle and eats prey. " * 4),
    "https://b.test/leopard": ("Leopard", "A leopard is a cat of the jungle and eats prey. " * 4),
    "https://c.test/car": ("Jaguar car", "The jaguar is a car with a fast engine. " * 4),
    "https://d.test/delhi": ("Delhi", "Delhi is a city. 28.61; 77.23 It is big. " * 4),
    "https://d.test/agra": ("Agra", "Agra is a city. 27.18; 78.02 It is big too. " * 4),
    "https://d.test/gurgaon": ("Gurgaon", "Gurgaon is a city. 28.45; 77.03 It is new. " * 4),
}


@pytest.fixture
def data(tmp_path):
    store = Store(tmp_path / "nexus.db")
    for url, (title, text) in PAGES.items():
        page = Page(title=title, text=text, headings=title)
        store.save_page(url, page, url, None, None, None, "Tue, 04 Jun 2024 10:00:00 GMT")
    build_index(store, tmp_path / "index")
    store.close()
    return tmp_path


@pytest.fixture
def client(data):
    with TestClient(create_app(data)) as client:
        yield client


def ask(client, q, session="", **params):
    headers = {"X-Nexus-Session": session} if session else {}
    response = client.get("/api/search", params={"q": q, **params}, headers=headers)
    assert response.status_code == 200
    return response.json()


def names(body):
    return [hit["url"].rsplit("/", 1)[1] for hit in body["results"]]


def test_more_like_this(client):
    before = ask(client, "jaguar")
    assert set(names(before)) == {"cat", "car"}
    liked = next(hit["id"] for hit in before["results"] if hit["url"].endswith("/cat"))
    other = next(hit["id"] for hit in before["results"] if hit["url"].endswith("/car"))
    after = ask(client, "jaguar", like=[liked], unlike=[other])
    assert names(after)[0] == "cat"
    assert "leopard" in names(after)


def test_places_and_dates(client):
    assert coordinates("x 28.61; 77.23 y") == (28.61, 77.23)
    assert coordinates("version 3.14; 2024.123") is None
    assert distance_km((28.61, 77.23), (27.18, 78.02)) == pytest.approx(177, abs=5)
    assert set(names(ask(client, "city near:delhi"))) == {"delhi", "gurgaon"}
    unknown = ask(client, "city near:atlantis")
    assert len(unknown["results"]) == 3
    assert "atlantis" in unknown["notes"][0]
    assert len(names(ask(client, "city after:2024 before:2025"))) == 3
    assert names(ask(client, "city after:2025")) == []
    assert "language model" in ask(client, "city topic:sports")["notes"][0]


def test_log_and_clicks(client, data):
    body = ask(client, "jaguar", session="tab-1")
    click = {"query_id": body["query_id"], "rank": 1}
    assert client.post("/api/click", json=click).status_code == 204
    assert client.post("/api/click", json={**click, "rank": 9}).status_code == 404
    # A plain form from another site is refused.
    assert client.post("/api/click", data={"query_id": 1, "rank": 1}).status_code == 422
    assert ask(client, "jaguar")["query_id"] is None  # no session, no log
    bad = client.get("/api/search", params={"q": "x"}, headers={"X-Nexus-Session": "<b>"})
    assert bad.status_code == 422


def test_log_can_be_switched_off(data, monkeypatch):
    monkeypatch.setenv("NEXUS_QUERY_LOG", "off")
    with TestClient(create_app(data)) as client:
        assert ask(client, "jaguar", session="tab-1")["query_id"] is None
        assert client.post("/api/click", json={"query_id": 1, "rank": 1}).status_code == 204
    assert not (data / "queries.db").exists()


def test_sponsored_results_are_separate(data):
    ad = {"title": "Cars", "text": "", "url": "https://ads.test", "keywords": ["jaguar"], "bid": 1}
    bad = {**ad, "url": "javascript:alert(1)"}
    (data / "ads.json").write_text(json.dumps([ad, bad]), encoding="utf-8")
    with TestClient(create_app(data)) as client:
        body = ask(client, "jaguar")
        assert [a["url"] for a in body["sponsored"]] == ["https://ads.test"]
        assert "https://ads.test" not in [hit["url"] for hit in body["results"]]
        assert ask(client, "leopard")["sponsored"] == []


def test_experiment_gets_a_steady_share_of_sessions(data):
    engine = Engine(data, experiment={"pagerank": 3.0})
    chosen = [engine._variant(f"session-{i}") for i in range(2000)]
    assert 0.03 < chosen.count("experiment") / 2000 < 0.07
    assert engine._variant("session-1") == engine._variant("session-1")
    assert engine._variant("") == "control"
    engine.close()


def test_related_endpoint(client):
    assert client.get("/api/related", params={"q": "city"}).status_code == 200
    started = time.perf_counter()
    assert client.get("/api/related", params={"q": "nothingatall"}).json() == []
    assert time.perf_counter() - started < 1
