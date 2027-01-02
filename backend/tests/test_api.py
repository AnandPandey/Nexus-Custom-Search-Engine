import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from nexus import engine as engine_module
from nexus.api import create_app
from nexus.extract import Page, extract
from nexus.feeds import parse_listing
from nexus.pipeline import build_index, shorten
from nexus.robots import Robots
from nexus.store import Store

PAGES = {
    "https://docs.test/loop": ("Event loop", "The event loop runs asynchronous tasks. " * 3),
    "https://docs.test/dict": ("Dictionaries", "A dictionary maps keys to values. " * 3),
    "https://docs.test/evil": ("Evil <script>", "Some <img src=x onerror=alert(1)> dictionary"),
}


def save(store, url, title, text, **extra):
    page = Page(title=title, text=text, headings=title, **extra)
    return store.save_page(url, page, f"{title}{text}", None, None, None, None)


@pytest.fixture
def data(tmp_path):
    store = Store(tmp_path / "nexus.db")
    for url, (title, text) in PAGES.items():
        save(store, url, title, text)
    build_index(store, tmp_path / "index")
    yield tmp_path, store
    store.close()


@pytest.fixture
def client(data):
    with TestClient(create_app(data[0])) as client:
        yield client


def urls(response):
    return [hit["url"].rsplit("/", 1)[1] for hit in response.json()["results"]]


def test_search(client):
    response = client.get("/api/search", params={"q": "event loop"})
    assert response.status_code == 200
    assert urls(response) == ["loop"]
    hit = response.json()["results"][0]
    assert set(hit["features"]) == {"bm25f", "pagerank", "proximity", "title_match"}
    assert hit["score"] == pytest.approx(sum(hit["features"].values()), abs=1e-3)
    assert response.json()["cached"] is False
    assert client.get("/api/search", params={"q": " event  loop "}).json()["cached"] is True


def test_spelling(client):
    body = client.get("/api/search", params={"q": "dictionry"}).json()
    assert body["corrected_to"] == "dictionary"
    assert len(body["results"]) == 2


def test_page_text_is_never_markup(client):
    body = client.get("/api/search", params={"q": "dictionary onerror"}).json()
    evil = next(hit for hit in body["results"] if hit["url"].endswith("evil"))
    assert all(set(part) == {"text", "hit"} for part in evil["snippet"] + evil["title"])
    assert "default-src 'self'" in client.get("/").headers["content-security-policy"]


def test_paging(client):
    first = client.get("/api/search", params={"q": "dictionary", "size": 1, "page": 1})
    second = client.get("/api/search", params={"q": "dictionary", "size": 1, "page": 2})
    assert first.json()["total"] == 2
    assert sorted(urls(first) + urls(second)) == ["dict", "evil"]
    assert urls(client.get("/api/search", params={"q": "dictionary", "page": 9})) == []


@pytest.mark.parametrize(
    "params", [{}, {"q": ""}, {"q": "x" * 301}, {"q": "x", "page": 0}, {"q": "x", "size": 51}]
)
def test_bad_requests(client, params):
    assert client.get("/api/search", params=params).status_code == 422


def test_suggest_stats_health(client):
    assert client.get("/api/suggest", params={"q": "ev"}).json() == ["Event loop", "Evil <script>"]
    assert client.get("/api/stats").json()["index"]["documents"] == 3
    assert client.get("/api/topics").json() == []  # the tests run without the model
    assert client.get("/api/health").json()["status"] == "ok"


def test_searches_do_not_wait_for_statistics(client, monkeypatch):
    counting, go_on = threading.Event(), threading.Event()
    count = Store.counts

    def slow_counts(store):
        with store._lock:
            counting.set()
            assert go_on.wait(10)
            return count(store)

    monkeypatch.setattr(Store, "counts", slow_counts)
    with ThreadPoolExecutor() as pool:
        stats = pool.submit(client.get, "/api/stats")
        assert counting.wait(10)
        try:
            found = pool.submit(client.get, "/api/search", params={"q": "event"}).result(5)
        finally:
            go_on.set()
        assert found.json()["total"] == 1
        assert stats.result(10).json()["crawl"]["pages"] == 3


def test_only_a_few_searches_run_at_once(client, monkeypatch):
    lock, running, most = threading.Lock(), 0, 0
    search = engine_module.Engine._search

    def counted(*args):
        nonlocal running, most
        with lock:
            running += 1
            most = max(most, running)
        time.sleep(0.02)
        try:
            return search(*args)
        finally:
            with lock:
                running -= 1

    monkeypatch.setattr(engine_module.Engine, "_search", counted)
    with ThreadPoolExecutor(12) as pool:
        queries = [{"q": f"event {number}"} for number in range(24)]
        answers = list(pool.map(lambda q: client.get("/api/search", params=q), queries))
    assert all(answer.status_code == 200 for answer in answers)
    assert 1 < most <= engine_module.MAX_RUNNING


def test_new_index_is_served_without_restart(client, data, monkeypatch):
    monkeypatch.setattr(engine_module, "RELOAD_SECONDS", -1)
    path, store = data
    save(store, "https://docs.test/new", "Sockets", "Networking")
    save(store, "https://docs.test/loop", "Selectors", "Waiting for input")
    store.remove_page("https://docs.test/dict")
    summary = build_index(store, path / "index")
    assert (summary["indexed"], summary["removed"]) == (2, 1)
    engine, deadline = client.app.state.engine, time.monotonic() + 10
    while engine.view().snapshot.generation != summary["generation"]:
        assert time.monotonic() < deadline, "the new index was never picked up"
        time.sleep(0.02)
    assert urls(client.get("/api/search", params={"q": "sockets"})) == ["new"]
    assert urls(client.get("/api/search", params={"q": '"event loop"'})) == []
    assert urls(client.get("/api/search", params={"q": "dictionary"})) == ["evil"]


def test_starts_without_an_index(tmp_path):
    with TestClient(create_app(tmp_path)) as client:
        assert client.get("/api/search", params={"q": "x"}).json()["results"] == []


def test_site_name_is_dropped_from_titles():
    titles = ["csv \u2014 CSV files \u2014 Docs", "json \u2014 Docs", "re - Docs", "Home", "A - B"]
    assert shorten(titles) == ["csv \u2014 CSV files", "json", "re", "Home", "A - B"]


def test_search_engines_can_list_the_site(data, monkeypatch):
    monkeypatch.setenv("NEXUS_PUBLIC_URL", "https://nexus.test/")
    with TestClient(create_app(data[0])) as client:
        # Nexus's own readers must understand what Nexus publishes.
        rules = Robots(client.get("/robots.txt").text, "AnyBot")
        assert rules.sitemaps == ["https://nexus.test/sitemap.xml"]
        listed = [url for url, _ in parse_listing(client.get("/sitemap.xml").content).pages]
        assert listed == ["https://nexus.test/", "https://nexus.test/about.html"]
        for url in listed:
            page = client.get(url.removeprefix("https://nexus.test"))
            assert page.status_code == 200
            assert page.headers["link"] == f'<{url}>; rel="canonical"'
            assert "x-robots-tag" not in page.headers
            found = extract(page.content, url)
            assert "search engine" in found.title
            assert "search engine" in found.text
        # Google checks this tag again from time to time, so it has to stay.
        assert '<meta name="google-site-verification" content="' in client.get("/").text
        assert client.get("/?q=loop").headers["x-robots-tag"] == "noindex"
        assert client.get("/api/search?q=loop").headers["x-robots-tag"] == "noindex"


def test_no_public_address_no_sitemap(client):
    assert client.get("/sitemap.xml").status_code == 404
    assert "Sitemap" not in client.get("/robots.txt").text
