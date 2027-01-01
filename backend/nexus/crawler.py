"""A polite, resumable, multi-threaded web crawler.

The frontier keeps one queue per host and hands out a host only when its delay has
passed and no other worker is on it (the Mercator design). So one slow site never
blocks the others, and no site ever sees two requests from us at the same time.
Every state change is stored first, so a stopped crawl continues where it ended.
"""

import heapq
import ipaddress
import logging
import re
import socket
import threading
import time
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
from urllib.parse import urljoin, urlsplit

import requests

from .analysis import tokenize
from .cluster import shard_of
from .dedupe import MIN_WORDS, NearDuplicates, simhash
from .extract import Page, extract
from .feeds import parse_listing, unpack
from .robots import Robots
from .store import Store
from .urls import canonicalize, host_of

log = logging.getLogger("nexus.crawler")

USER_AGENT = "NexusBot/1.0"
MAX_BYTES = 8_000_000
TIMEOUT = (5, 15)
MAX_ATTEMPTS = 3
MAX_CRAWL_DELAY = 30.0


@dataclass
class CrawlConfig:
    max_pages: int = 500
    max_depth: int = 5
    workers: int = 8
    delay: float = 1.0  # seconds between requests to one host
    scopes: tuple[str, ...] = ()  # URL prefixes; empty = the hosts of the seeds
    max_per_host: int | None = None  # URLs taken from one host, so none can dominate
    exclude: str = ""  # regex: such links are ignored, such seeds are used only for links
    processes: int = 0  # parse pages in this many processes; 0 = in the crawling threads
    allow_private: bool = False  # tests crawl localhost
    sitemaps: bool = False  # also take the pages listed in the sites' sitemaps
    shard: tuple[int, int] = (0, 1)  # (i, n): only hosts that hash to crawler i of n
    # Focused crawling: how well a page fits the topic. Poor pages are dropped with
    # their links, because pages on a topic mostly link to others on it.
    relevance: Callable[[Page], float] | None = None
    min_relevance: float = 0.6


@dataclass
class Task:
    url: str
    depth: int
    attempts: int = 0
    fetched_at: float = 0.0  # when the response was complete


class Retry(Exception):
    def __init__(self, reason: str, after: float = 0.0):
        super().__init__(reason)
        self.after = after


class Rejected(Exception):
    """A URL we must not fetch, or content we do not want."""


def analyse(html: bytes, url: str, charset: str | None) -> tuple[Page, str, int | None]:
    """The CPU-heavy part of a fetch: the page, its content hash and its fingerprint."""
    page = extract(html, url, charset)
    words = [token.word for token in tokenize(page.text)]
    fingerprint = simhash(words) if len(words) >= MIN_WORDS else None
    return page, sha256(" ".join(words).encode()).hexdigest(), fingerprint


class Frontier:
    def __init__(self, budget: int):
        self._condition = threading.Condition()
        self._queues: defaultdict[str, list[tuple[int, int, Task]]] = defaultdict(list)
        self._ready: list[tuple[float, str]] = []  # (time, host) for idle hosts with work
        self._busy: set[str] = set()
        self._next_time: dict[str, float] = {}
        self._order = 0
        self._budget = budget
        self._stopped = False

    def put(self, task: Task) -> None:
        host = urlsplit(task.url).netloc
        with self._condition:
            queue = self._queues[host]
            idle = not queue and host not in self._busy
            self._order += 1
            # Breadth first: pages near the seeds tend to matter more.
            heapq.heappush(queue, (task.depth, self._order, task))
            if idle:
                heapq.heappush(self._ready, (self._next_time.get(host, 0.0), host))
            self._condition.notify()

    def take(self) -> Task | None:
        """The next task whose host is ready. Blocks; None means the crawl is over."""
        with self._condition:
            while True:
                if self._stopped or (not self._ready and not self._busy):
                    self._condition.notify_all()
                    return None
                # Count work in flight, so parallel workers cannot overshoot the budget.
                if self._budget - len(self._busy) <= 0:
                    if not self._busy:
                        self._condition.notify_all()
                        return None
                    self._condition.wait()
                    continue
                if not self._ready:
                    self._condition.wait()
                    continue
                wait = self._ready[0][0] - time.monotonic()
                if wait > 0:
                    self._condition.wait(wait)
                    continue
                _, host = heapq.heappop(self._ready)
                self._busy.add(host)
                return heapq.heappop(self._queues[host])[2]

    def release(self, task: Task, delay: float, stored: bool) -> None:
        host = urlsplit(task.url).netloc
        with self._condition:
            self._busy.discard(host)
            self._budget -= stored
            self._next_time[host] = time.monotonic() + delay
            if self._queues[host]:
                heapq.heappush(self._ready, (self._next_time[host], host))
            self._condition.notify_all()

    def stop(self) -> None:
        with self._condition:
            self._stopped = True
            self._condition.notify_all()


class Crawler:
    def __init__(self, store: Store, config: CrawlConfig):
        self.store = store
        self.config = config
        self.stats: defaultdict[str, int] = defaultdict(int)
        self._frontier = Frontier(config.max_pages)
        self._robots: dict[str, Robots] = {}
        self._exclude = re.compile(config.exclude) if config.exclude else None
        self._per_host = store.frontier_hosts()
        self._host_lock = threading.Lock()
        self._pool: ProcessPoolExecutor | None = None
        self._local = threading.local()
        self._dedupe_lock = threading.Lock()
        self._near = NearDuplicates()
        for page_id, fingerprint in store.fingerprints():
            self._near.add(page_id, fingerprint)

    def run(self, seeds: list[str]) -> dict[str, int]:
        urls = [url for seed in seeds if (url := canonicalize(seed, listing=True))]
        self._scopes = self.config.scopes or tuple(
            "{0.scheme}://{0.netloc}/".format(urlsplit(url)) for url in urls
        )
        self.store.enqueue([(url, 0) for url in urls])
        for url, depth, attempts in self.store.queued():
            # With no seeds this resumes everything that is still queued.
            if self._mine(url) and (not self._scopes or url.startswith(self._scopes)):
                self._frontier.put(Task(url, depth, attempts))
        if self.config.processes:
            self._pool = ProcessPoolExecutor(self.config.processes)
        threads = [
            threading.Thread(target=self._work, name=f"crawl-{i}", daemon=True)
            for i in range(self.config.workers)
        ]
        for thread in threads:
            thread.start()
        try:
            for thread in threads:
                while thread.is_alive():
                    thread.join(0.5)  # short joins keep Ctrl+C working on Windows
        except KeyboardInterrupt:
            log.info("stopping; run the same command again to continue")
            self._frontier.stop()
            for thread in threads:
                thread.join()
        finally:
            if self._pool:
                self._pool.shutdown()
        return dict(self.stats)

    def _mine(self, url: str) -> bool:
        """Several crawlers can share one database. Each takes its own hosts, so none
        has to ask the others whether it is polite to contact a host now."""
        number, crawlers = self.config.shard
        return crawlers == 1 or shard_of(host_of(url), crawlers) == number

    def _put(self, new: list[tuple[str, int]]) -> None:
        for url, depth in new:
            if self._mine(url):
                self._frontier.put(Task(url, depth))

    def _work(self) -> None:
        while (task := self._frontier.take()) is not None:
            delay, stored = self.config.delay, False
            try:
                delay = self._delay(task.url)
                stored = self._process(task)
            except Rejected as error:
                self.stats["rejected"] += 1
                self.store.finish(task.url, "blocked", str(error))
            except (Retry, requests.RequestException) as error:
                task.attempts += 1
                if task.attempts < MAX_ATTEMPTS:
                    self.stats["retried"] += 1
                    # Exponential backoff, or what the server asked for.
                    after = getattr(error, "after", 0.0)
                    delay = max(delay, min(after, 120.0), delay * 2**task.attempts)
                    self.store.finish(task.url, "queued", str(error), task.attempts)
                    self._frontier.put(task)
                else:
                    self.stats["failed"] += 1
                    self.store.finish(task.url, "failed", str(error), task.attempts)
            except Exception as error:  # one broken page must not end the crawl
                log.exception("unexpected error on %s", task.url)
                self.stats["failed"] += 1
                self.store.finish(task.url, "failed", repr(error), task.attempts)
            finally:
                # Parsing time counts towards the delay: the host is idle meanwhile.
                waited = time.monotonic() - task.fetched_at if task.fetched_at else 0.0
                task.fetched_at = 0.0
                self._frontier.release(task, max(0.0, delay - waited), stored)

    # -- fetching ----------------------------------------------------------------

    def _session(self) -> requests.Session:
        if not hasattr(self._local, "session"):
            self._local.session = requests.Session()
            self._local.session.headers.update(
                {
                    "User-Agent": USER_AGENT,
                    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9",
                }
            )
        return self._local.session

    def _check_address(self, url: str) -> None:
        """Links are untrusted input: never let one point us at an internal service."""
        if self.config.allow_private:
            return
        parts = urlsplit(url)
        try:
            found = socket.getaddrinfo(parts.hostname, parts.port or 443, type=socket.SOCK_STREAM)
        except OSError as error:
            raise Retry(f"DNS lookup failed: {error}") from error
        for entry in found:
            if not ipaddress.ip_address(entry[4][0].split("%")[0]).is_global:
                raise Rejected("resolves to a non-public address")

    def _get(self, url: str, headers: dict | None = None) -> requests.Response:
        self._check_address(url)
        # Redirects are never followed blindly: each hop must pass the same checks.
        return self._session().get(
            url, headers=headers, timeout=TIMEOUT, allow_redirects=False, stream=True
        )

    @staticmethod
    def _read(response: requests.Response, limit: int) -> bytes:
        body = bytearray()
        for chunk in response.iter_content(65536):
            body += chunk
            if len(body) > limit:
                raise Rejected("response too large")
        return bytes(body)

    def _rules(self, url: str) -> Robots:
        """robots.txt of the site. Only the worker that holds the host gets here."""
        origin = "{0.scheme}://{0.netloc}".format(urlsplit(url))
        if origin in self._robots:
            return self._robots[origin]
        rules = Robots()
        target = f"{origin}/robots.txt"
        for _ in range(5):
            with self._get(target) as response:
                if response.is_redirect:
                    target = urljoin(target, response.headers["Location"])
                    continue
                if response.status_code >= 500 or response.status_code == 429:
                    raise Retry(f"robots.txt: HTTP {response.status_code}")  # RFC 9309
                if response.status_code == 200:
                    text = self._read(response, 500_000).decode("utf-8", "replace")
                    rules = Robots(text)
                break
        self._robots[origin] = rules
        if self.config.sitemaps:
            listed = rules.sitemaps or [f"{origin}/sitemap.xml"]
            self._add_listings([url for url in listed if host_of(url) == host_of(origin)])
        return rules

    def _add_listings(self, urls: list[str]) -> None:
        found = [url for raw in urls if (url := canonicalize(raw, listing=True))]
        self._put(self.store.enqueue([(url, 0) for url in found]))

    def _process_listing(self, url: str, data: bytes) -> bool:
        """Queue the pages of a sitemap or feed. False if it is something else."""
        try:
            listing = parse_listing(unpack(data, MAX_BYTES))
        except (ValueError, OSError, EOFError) as error:
            raise Rejected(f"bad sitemap or feed: {error}") from error
        if listing is None:
            return False
        self._add_listings(listing.listings)
        pages = [(page, when) for raw, when in listing.pages if (page := canonicalize(raw, url))]
        self._discover([page for page, _ in pages], 1)
        # The modification time tells which known pages to fetch again.
        stale = self.store.changed_since([(page, when) for page, when in pages if when])
        self.store.requeue(stale)
        self._put([(page, 1) for page in stale])
        if listing.ttl is not None:
            self.store.save_feed(url, listing.ttl)
        self.stats["listings"] += 1
        self.store.finish(url, "done", "sitemap or feed")
        return True

    def _delay(self, url: str) -> float:
        return max(self.config.delay, min(self._rules(url).delay, MAX_CRAWL_DELAY))

    def _process(self, task: Task) -> bool:
        """Fetch and store one page. True if a page was stored."""
        url = task.url
        if not self._rules(url).allows(url):
            raise Rejected("disallowed by robots.txt")
        with self._get(url, self.store.validators(url)) as response:
            status = response.status_code
            if status == 304:
                self.stats["unchanged"] += 1
                self.store.touch(url)
                self.store.finish(url, "done", "not modified")
                return False
            if response.is_redirect:
                target = canonicalize(response.headers["Location"], url)
                self.stats["redirects"] += 1
                self._forward(task, target, f"HTTP {status}")
                return False
            if status == 429 or status >= 500:
                after = response.headers.get("Retry-After", "")
                raise Retry(f"HTTP {status}", float(after) if after.isdigit() else 0.0)
            if status in (404, 410):
                self.store.remove_page(url)
            if status != 200:
                raise Rejected(f"HTTP {status}")
            content_type = response.headers.get("Content-Type", "").lower()
            listing = "xml" in content_type and "xhtml" not in content_type
            listing |= urlsplit(url).path.lower().endswith((".xml", ".gz"))
            if not listing and "html" not in content_type:
                raise Rejected(f"not HTML: {content_type}")
            html = self._read(response, MAX_BYTES)
            charset = response.encoding if "charset" in content_type else None
            robots_header = response.headers.get("X-Robots-Tag", "").lower()
            etag, modified = response.headers.get("ETag"), response.headers.get("Last-Modified")

        task.fetched_at = time.monotonic()
        if listing:
            if not self._process_listing(url, html):
                raise Rejected(f"not HTML: {content_type}")
            return False
        if self._pool:
            # Threads share one core in Python; parsing is what would use it up.
            page, content_hash, fingerprint = self._pool.submit(
                analyse, html, url, charset
            ).result()
        else:
            page, content_hash, fingerprint = analyse(html, url, charset)
        if page.canonical and page.canonical != url and host_of(page.canonical) == host_of(url):
            self.stats["canonicalized"] += 1
            self._forward(task, page.canonical, "canonical link")
            return False
        relevance = self.config.relevance
        if relevance and task.depth and relevance(page) < self.config.min_relevance:
            self.stats["off topic"] += 1
            self.store.finish(url, "done", "off topic")
            return False
        if task.depth < self.config.max_depth:
            self._discover([target for target, _ in page.links], task.depth + 1)
        if self._exclude and self._exclude.search(url):
            self.store.finish(url, "done", "used for links only")
            return False
        if page.noindex or "noindex" in robots_header or "none" in robots_header:
            self.store.remove_page(url)
            self.store.finish(url, "done", "noindex")
            return False

        # Look up and insert as one step, or two copies fetched together both pass.
        with self._dedupe_lock:
            duplicate = self.store.same_content(content_hash, url)
            if duplicate is None and fingerprint is not None:
                duplicate = self._near.find(fingerprint, ignore=self.store.page_id(url))
            page_id = self.store.save_page(
                url, page, content_hash, fingerprint, duplicate, etag, modified
            )
            if duplicate is None and fingerprint is not None:
                self._near.add(page_id, fingerprint)
        self.store.finish(url, "done", "duplicate" if duplicate else "")
        self.stats["duplicates" if duplicate else "stored"] += 1
        done = self.stats["stored"] + self.stats["duplicates"]
        if done % 25 == 0:
            log.info("%d pages stored", done)
        return True

    def _forward(self, task: Task, target: str | None, note: str) -> None:
        """The content lives elsewhere: remember the alias, and queue the real URL."""
        self.store.remove_page(task.url)
        self.store.finish(task.url, "done", note, resolved_to=target)
        if target and task.depth == 0:
            # The user asked for this page, so scope and exclusions do not apply to its
            # new address. Robots and address checks still do.
            self._put(self.store.enqueue([(target, 0)]))
        elif target:
            self._discover([target], task.depth)

    def _discover(self, urls: list[str], depth: int) -> None:
        wanted = [
            (url, depth)
            for url in urls
            if (not self._scopes or url.startswith(self._scopes))
            and not (self._exclude and self._exclude.search(url))
        ]
        limit = self.config.max_per_host
        with self._host_lock:
            if limit is not None:
                room = []
                for url, _ in self.store.unseen(wanted):
                    host = host_of(url)
                    if self._per_host.get(host, 0) < limit:
                        self._per_host[host] = self._per_host.get(host, 0) + 1
                        room.append((url, depth))
                wanted = room
            new = self.store.enqueue(wanted)
        self._put(new)
