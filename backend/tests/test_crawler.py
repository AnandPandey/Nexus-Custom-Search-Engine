import threading
import time
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from nexus.cluster import shard_of
from nexus.crawler import CrawlConfig, Crawler
from nexus.dedupe import NearDuplicates, simhash
from nexus.extract import extract
from nexus.pagerank import normalize, pagerank
from nexus.robots import Robots
from nexus.store import Store
from nexus.urls import canonicalize

LONG = " ".join(f"word{i} text{i % 7}" for i in range(300))


def html(body, head=""):
    return (
        200,
        {"Content-Type": "text/html; charset=utf-8"},
        f"<html><head>{head}</head><body>{body}",
    )


@pytest.fixture
def site():
    """A local web server whose pages are a dict: path -> (status, headers, body)."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            server = self.server
            with server.lock:
                server.requests.append((self.path, time.monotonic(), dict(self.headers)))
                server.active += 1
                server.most_active = max(server.most_active, server.active)
            page = server.pages.get(self.path, (404, {}, "gone"))
            status, headers, body = page(self) if callable(page) else page
            with server.lock:
                server.active -= 1
            self.send_response(status)
            for name, value in headers.items():
                self.send_header(name, value)
            self.send_header("Content-Length", str(len(body.encode())))
            self.end_headers()
            self.wfile.write(body.encode())

        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.lock, server.requests, server.pages = threading.Lock(), [], {}
    server.active = server.most_active = 0
    server.url = f"http://127.0.0.1:{server.server_port}"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


@pytest.fixture
def store(tmp_path):
    store = Store(tmp_path / "nexus.db")
    yield store
    store.close()


def crawl(site, store, *, seeds=("/",), **options):
    config = CrawlConfig(**{"delay": 0.01, "workers": 4, "allow_private": True, **options})
    return Crawler(store, config).run([site.url + seed for seed in seeds])


def paths(site):
    return Counter(path for path, _, _ in site.requests)


def states(store, site):
    return {
        row["url"].removeprefix(site.url): (row["state"], row["note"])
        for row in store._all("SELECT url, state, note FROM frontier")
    }


def test_follows_links_once_and_obeys_robots(site, store):
    site.pages = {
        "/robots.txt": (200, {}, "User-agent: *\nDisallow: /private"),
        "/": html('<a href="/a#top">A</a><a href="/a?utm_source=x">A</a><a href="/private/x">P</a>'
                  '<a href="/b" rel="nofollow">B</a><a href="https://other.test/">O</a>one'),
        "/a": html('<a href="/">home</a> two'),
    }  # fmt: skip
    stats = crawl(site, store)
    assert stats["stored"] == 2
    assert paths(site) == {"/robots.txt": 1, "/": 1, "/a": 1}
    assert states(store, site)["/private/x"] == ("blocked", "disallowed by robots.txt")


def test_unavailable_robots_means_do_not_crawl(site, store):
    site.pages = {"/robots.txt": (503, {}, ""), "/": html("hello")}
    crawl(site, store)
    assert "/" not in paths(site)
    assert states(store, site)["/"][0] == "failed"


def test_one_request_at_a_time_with_a_delay(site, store):
    links = "".join(f'<a href="/p{i}">p</a>' for i in range(8))
    site.pages = {"/": html(links), **{f"/p{i}": html(f"page {i}") for i in range(8)}}
    crawl(site, store, delay=0.1, workers=8)
    times = [at for path, at, _ in site.requests if path != "/robots.txt"]
    gaps = [b - a for a, b in zip(times, times[1:], strict=False)]
    assert len(times) == 9
    assert min(gaps) >= 0.09
    assert site.most_active == 1


def test_page_budget_is_exact_and_crawl_resumes(site, store):
    links = "".join(f'<a href="/p{i}">p</a>' for i in range(20))
    site.pages = {"/": html(links), **{f"/p{i}": html(f"page {i}") for i in range(20)}}
    assert crawl(site, store, max_pages=6)["stored"] == 6
    assert Crawler(store, CrawlConfig(delay=0.01, allow_private=True)).run([])["stored"] == 15
    assert all(count == 1 for path, count in paths(site).items() if path != "/robots.txt")


def test_retries_then_succeeds(site, store):
    answers = iter([(503, {}, ""), (429, {"Retry-After": "0"}, "")])
    site.pages = {"/": lambda _: next(answers, html("finally"))}
    stats = crawl(site, store)
    assert (stats["retried"], stats["stored"]) == (2, 1)


def test_redirects_and_canonicals_resolve_to_one_page(site, store):
    site.pages = {
        "/": html('<a href="/old">Guide link</a><a href="/copy">copy</a>'),
        "/old": (301, {"Location": "/new"}, ""),
        "/copy": html("x", '<link rel="canonical" href="/new">'),
        "/new": html("the guide"),
    }
    crawl(site, store)
    resolve = store.resolver()
    assert resolve[site.url + "/old"] == resolve[site.url + "/copy"] == resolve[site.url + "/new"]
    _, anchors = store.link_graph()
    assert "guide link" in anchors[resolve[site.url + "/new"]]


def test_duplicates_noindex_and_non_html(site, store):
    site.pages = {
        "/": html('<a href="/1">1</a><a href="/2">2</a><a href="/3">3</a><a href="/4">4</a>'),
        "/1": html(LONG),
        "/2": html(LONG + " changed"),
        "/3": html("secret", '<meta name="robots" content="noindex">'),
        "/4": (200, {"Content-Type": "application/pdf"}, "%PDF"),
    }
    stats = crawl(site, store)
    assert (stats["stored"], stats["duplicates"]) == (2, 1)
    assert states(store, site)["/3"] == ("done", "noindex")
    assert states(store, site)["/4"][0] == "blocked"


def test_refresh_is_conditional_and_notices_removal(site, store):
    def home(request):
        if request.headers.get("If-None-Match") == '"v1"':
            return 304, {}, ""
        status, headers, body = html('<a href="/a">a</a> home')
        return status, {**headers, "ETag": '"v1"'}, body

    site.pages = {"/": home, "/a": html("a page")}
    crawl(site, store)
    del site.pages["/a"]
    assert store.requeue_older_than(time.time() + 1) == 2
    assert crawl(site, store, seeds=())["unchanged"] == 1
    assert len(store.removed()) == 1
    assert store.counts()["pages"] == 1


def test_internal_addresses_are_refused(site, store):
    site.pages = {"/": html("internal admin page")}
    crawl(site, store, allow_private=False)
    assert site.requests == []
    assert states(store, site)["/"] == ("blocked", "resolves to a non-public address")


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("HTTP://Example.COM:80/a/../b#frag", "http://example.com/b"),
        ("https://example.com", "https://example.com/"),
        ("https://e.com//a/./b/", "https://e.com//a/b/"),
        ("https://e.com/?b=2&a=1&utm_source=x", "https://e.com/?a=1&b=2"),
        ("https://e.com/a b", "https://e.com/a%20b"),
        ("https://e.com/a%20b", "https://e.com/a%20b"),
        ("https://e.com/photo.JPG", None),
        ("mailto:someone@example.com", None),
        ("javascript:alert(1)", None),
        ("http://[bad", None),
        ("http://e.com:99999/", None),
    ],
)
def test_canonicalize(url, expected):
    assert canonicalize(url) == expected


def test_extract():
    page = extract(
        """<html lang="en"><title>My  page</title><nav><a href="/n">Nav</a></nav>
        <h1>Hello</h1><ul><li>one</li><li>two</li></ul><script>var x</script>
        <p>inline <b>bold</b>, done</p>""",
        "https://e.com/dir/",
    )
    assert (page.title, page.headings, page.lang) == ("My page", "Hello", "en")
    assert page.text == "My page Hello one two inline bold, done"
    assert page.links == [("https://e.com/n", "Nav")]


def test_near_duplicates():
    words = LONG.split()
    original, edited = simhash(words), simhash([*words[:-1], "edited"])
    other = simhash([f"different{i}" for i in range(600)])
    index = NearDuplicates()
    index.add(1, original)
    assert index.find(edited) == 1
    assert index.find(other) is None
    assert index.find(original, ignore=1) is None


def test_pagerank():
    # Everybody links to 1; 4 links nowhere.
    ranks = pagerank([1, 2, 3, 4], {1: {2}, 2: {1}, 3: {1, 4}})
    assert sum(ranks.values()) == pytest.approx(1)
    assert max(ranks, key=ranks.get) == 1
    assert min(ranks, key=ranks.get) == 3
    scaled = normalize(ranks)
    assert (scaled[1], scaled[3]) == (1.0, 0.0)
    cycle = pagerank([1, 2, 3], {1: {2}, 2: {3}, 3: {1}})
    assert list(cycle.values()) == pytest.approx([1 / 3] * 3)


ROBOTS = """
User-agent: otherbot
Disallow: /

User-agent: *
Crawl-delay: 2.5
Disallow: /private
Allow: /private/open
Disallow: /*.pdf$   # anywhere
Disallow: /*?sort=
Disallow: /wiki/Special:
"""


@pytest.mark.parametrize(
    ("path", "allowed"),
    [
        ("/", True), ("/private/x", False), ("/private/open/x", True), ("/a/b.pdf", False),
        ("/a/b.pdf.html", True), ("/list?sort=up", False), ("/list?page=2", True),
        ("/wiki/Special:Random", False), ("/wiki/India", True),
    ],
)  # fmt: skip
def test_robots_rules(path, allowed):
    assert Robots(ROBOTS).allows("https://e.com" + path) is allowed


def test_robots_groups():
    assert Robots(ROBOTS).delay == 2.5
    both = "User-agent: a\nUser-agent: NexusBot\nDisallow: /x\n\nUser-agent: *\nDisallow: /"
    assert Robots(both).allows("https://e.com/y") and not Robots(both).allows("https://e.com/x")
    assert Robots("").allows("https://e.com/") and Robots("User-agent: *\nDisallow:").allows("/")


def test_host_limit_and_excluded_hub(site, store):
    links = "".join(f'<a href="/p{i}">p</a>' for i in range(20)) + '<a href="/Talk:x">t</a>'
    site.pages = {"/Hub:": html(links), **{f"/p{i}": html(f"page {i}") for i in range(20)}}
    stats = crawl(site, store, seeds=("/Hub:",), max_per_host=5, exclude="/(Talk|Hub):")
    assert stats["stored"] == 5
    assert store.page_id(site.url + "/Hub:") is None
    assert "/Talk:x" not in paths(site)


def test_moved_seed_is_followed_despite_the_exclusion(site, store):
    site.pages = {
        "/Hub:old": (301, {"Location": "/Hub:new"}, ""),
        "/Hub:new": html('<a href="/a">a</a><a href="/Hub:other">x</a>'),
        "/a": html("article"),
    }
    assert crawl(site, store, seeds=("/Hub:old",), exclude="/Hub:")["stored"] == 1
    assert "/Hub:other" not in paths(site)


def test_parsing_in_other_processes(site, store):
    site.pages = {"/": html('<a href="/a">a</a> home'), "/a": html("other")}
    assert crawl(site, store, processes=1)["stored"] == 2


def test_sitemaps_and_feeds_lead_to_pages(site, store):
    listing = f"<urlset><url><loc>{site.url}/only-listed</loc></url></urlset>"
    feed = f"<rss><channel><ttl>45</ttl><item><link>{site.url}/news</link></item></channel></rss>"
    site.pages = {
        "/robots.txt": (200, {}, f"User-agent: *\nDisallow:\nSitemap: {site.url}/map.xml"),
        "/": html("home page one"),
        "/map.xml": (200, {"Content-Type": "application/xml"}, listing),
        "/feed.xml": (200, {"Content-Type": "application/rss+xml"}, feed),
        "/only-listed": html("no page links here two"),
        "/news": html("fresh news three"),
    }
    stats = crawl(site, store, seeds=("/", "/feed.xml"), sitemaps=True)
    assert stats["stored"] == 3
    assert stats["listings"] == 2
    assert store.feeds_due() == []  # not before 45 minutes have passed
    store.save_feed(f"{site.url}/feed.xml", 0)
    assert store.feeds_due() == [f"{site.url}/feed.xml"]


def test_sitemap_date_triggers_a_refresh(site, store):
    def listing(year):
        entry = f"<url><loc>{site.url}/</loc><lastmod>{year}-01-01</lastmod></url>"
        return 200, {"Content-Type": "text/xml"}, f"<urlset>{entry}</urlset>"

    site.pages = {"/": html("home"), "/old.xml": listing(2001), "/new.xml": listing(2999)}
    crawl(site, store)
    crawl(site, store, seeds=("/old.xml",))
    assert paths(site)["/"] == 1
    crawl(site, store, seeds=("/new.xml",))
    assert paths(site)["/"] == 2
    ((_, checks, changes, _, _),) = store.visits()
    assert (checks, changes) == (1, 0)


def test_crawlers_share_the_hosts(site, store):
    site.pages = {"/": html("home")}
    mine = shard_of("127.0.0.1", 2)
    assert crawl(site, store, shard=(1 - mine, 2)).get("stored", 0) == 0
    assert crawl(site, store, shard=(mine, 2))["stored"] == 1


def test_focused_crawl_drops_other_subjects(site, store):
    site.pages = {
        "/": html('start <a href="/tea">t</a><a href="/cars">c</a>'),
        "/tea": html("tea leaves"),
        "/cars": html('cars <a href="/more-cars">m</a>'),
        "/more-cars": html("more cars"),
    }
    crawl(site, store, relevance=lambda page: 1.0 if "tea" in page.text else 0.0)
    assert states(store, site)["/cars"] == ("done", "off topic")
    assert "/more-cars" not in paths(site)
    assert store.page_id(f"{site.url}/tea")
