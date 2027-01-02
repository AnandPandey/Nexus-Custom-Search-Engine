# Nexus

**Try it live: [nexus-search-vl6s.onrender.com](https://nexus-search-vl6s.onrender.com/)**. It runs on a free
server that sleeps when idle, so the first visit can take a minute. The live index holds 4,000 pages.

A web search engine written from scratch in Python: crawler, on-disk inverted index, ranking, spelling
correction, autocomplete, search by meaning and web page. No Elasticsearch, Lucene or Whoosh.
Third-party code is used for HTTP (`requests`, FastAPI), HTML parsing (BeautifulSoup), and for running
one small pre-trained language model (`onnxruntime`, `numpy`). The model is optional.

```
seeds -> crawler -> SQLite (pages, links, frontier) -> indexer -> segments on disk
                                                          |            |
                                              PageRank ---+            v
                 web page <- API <- snippets, cache <- re-ranking <- Block-Max WAND
```

## What it does

- **Crawls politely.** Obeys `robots.txt` and crawl delays, never opens two connections to one host,
  retries with backoff, resumes after a stop, skips exact and near duplicates (SimHash), refreshes
  pages with conditional requests, and refuses links to internal addresses.
- **Indexes to disk.** Compressed positional postings in immutable segments, with atomic commits,
  background-style merging, deletes, checksums, and rebuilds without downtime.
- **Ranks.** BM25F over title, headings, anchor text, URL and body, plus PageRank. The best 100
  candidates are re-ranked by word proximity, title match and closeness in meaning.
- **Understands.** "capital of india" finds Delhi, because passages are also compared as vectors. The
  model runs on your CPU and sends nothing anywhere.
- **Learns what you want.** "More like this" and "Not relevant" on any result, related searches, topics,
  places nearby, and a local query log that measures clicks and compares ranking variants.
- **Reads more than web pages.** Sitemaps, RSS and Atom feeds, and folders with Word, PowerPoint, Excel,
  PDF and text files.
- **Explains itself.** Every result shows what its score is made of.

| Query | Meaning |
|---|---|
| `event loop` | pages with either word; more and rarer words rank higher |
| `"event loop"` | the exact phrase |
| `+asyncio loop` | `asyncio` is required |
| `loop -threading` | without a word (also `-"a phrase"`) |
| `intitle:socket` | the word is in the title |
| `site:python.org` | a host and its subdomains |
| `cats OR dogs` | at least one of the words |
| `"tropical fish"~5` | within five words of each other, in any order |
| `topic:sports`, `near:delhi` | a subject; places within 100 km |
| `lang:en`, `filetype:pdf` | language; type of document |
| `after:2024`, `before:2025-06` | when the page last changed, if its server said so |

## Run it

Needs Python 3.12 or newer.

```
cd backend
python -m venv .venv
.venv\Scripts\activate          # Linux and macOS: source .venv/bin/activate
pip install -r requirements-dev.txt

python -m nexus crawl https://docs.python.org/3/library/index.html --scope https://docs.python.org/3/library/ --max-pages 100
python -m nexus model           # optional: search by meaning, downloads 34 MB
python -m nexus index
python -m nexus serve           # http://127.0.0.1:8000
```

### Crawl widely

`seeds/` has three lists: well-known topics on Wikipedia, its list of about 10,000 vital articles, and
30 other sites. Each crawl can be stopped and continued, and `nexus index` can run while it works.

```
python -m nexus crawl --seed-file ../seeds/wikipedia-topics.txt --max-depth 0
python -m nexus crawl --seed-file ../seeds/web.txt --max-depth 4 --max-pages 10000 --max-per-host 400 --workers 24 --processes 6
```

A single site is fetched at no more than one page per second, so the way to crawl faster is to crawl
more sites at once. Sites that refuse crawlers are left out.

| Command | Purpose |
|---|---|
| `nexus crawl [seeds]` | fetch pages; without seeds, continue the last crawl |
| `nexus crawl --refresh-days 7` | fetch pages older than a week again |
| `nexus crawl --refresh 500` | fetch the 500 pages that are probably most outdated |
| `nexus crawl URL --sitemaps --topic "cricket"` | use sitemaps; keep only pages on a subject |
| `nexus add FOLDER` | store the documents of a local folder |
| `nexus index [--full]` | index changed pages, or rebuild everything |
| `nexus search "event loop"` | search in the terminal |
| `nexus eval ../eval/general.json --models` | measure relevance, also of the classic models |
| `nexus pool "tea ceremony"` | list pages to judge for a new test query |
| `nexus log`, `nexus freshness` | searches and clicks; how outdated the pages are |
| `nexus lab text` | experiments: Zipf's law, compression codes, word associations and more |
| `nexus tune ../eval/general.json ../eval/python-docs.json` | choose ranking weights by cross-validation |
| `nexus bench` | measure speed on synthetic data |
| `nexus publish FOLDER` | make a small copy of the data for a public server |
| `nexus stats`, `nexus verify` | numbers; check the index files |

API: `/api/search?q=`, `/api/suggest?q=`, `/api/related?q=`, `/api/stats`, `/api/health`, and
documentation at `/docs`. Searches from the web page are logged in `queries.db` in the data folder, with a
random number per browser tab and no address; `NEXUS_QUERY_LOG=off` turns that off.
Tests: `pytest` in `backend/`. Data goes to `backend/data`, or to `NEXUS_DATA_DIR`.

## Put it online so search engines can list it

[docs/DEPLOY.md](docs/DEPLOY.md) compares free hosting offers and explains every step. In short:
`nexus publish` makes a small copy of the data, the `Dockerfile` builds a server around it, and `render.yaml` or
`deploy/compose.yaml` runs it.

The start page and [about.html](frontend/about.html) are meant to be listed. Result pages and the API are
marked `noindex`, because search engines treat pages of search results as spam.

## Results

**Relevance.** 15,656 pages from 32 sites and two sets of hand-judged questions, each written before the
ranking was measured on it: 46 general ones such as "father of the indian nation"
([eval/general.json](eval/general.json); 21 more wait for pages that are not crawled yet) and 50 about
Python ([eval/python-docs.json](eval/python-docs.json)). The score is nDCG@10, where 1 is perfect:

| Ranking | General | Right page first | Python | Right page first |
|---|---|---|---|---|
| BM25 on body text only | 0.748 | 57% | 0.743 | 60% |
| + fields (BM25F) | 0.746 | 57% | 0.774 | 64% |
| + PageRank | 0.784 | 65% | 0.727 | 56% |
| + re-ranking | 0.781 | 63% | 0.802 | 68% |
| + meaning (default) | **0.839** | 74% | **0.835** | 72% |

The weights were chosen on the same questions, so this table is a little optimistic. In two-fold
cross-validation, where each question is scored with weights chosen without it, the default ranking gets
**0.818** over both sets. A paired t-test supports the gain from meaning on the general questions
(p = 0.015) but not on the Python ones (p = 0.09): technical questions already use the words of the page.


**Speed.** Retrieval and re-ranking on 20,000 synthetic documents (3 million words), one laptop, pure
Python, median of 100 queries:

| Query | Score everything | Block-Max WAND | Documents scored |
|---|---|---|---|
| 2 words | 8.8 ms | 10.3 ms | 5,928 -> 2,797 |
| 3 words | 13.9 ms | 11.5 ms | 7,665 -> 2,435 |
| 5 words | 24.4 ms | 22.8 ms | 11,628 -> 2,586 |

WAND avoids 53 to 78% of the scoring but saves little time, because in Python a skip decision costs
about as much as scoring a document. Indexing runs at about 500 documents per second.

On the 15,656 crawled pages a complete uncached search, with meaning and snippets, takes 154 ms at the median
and 420 ms at the 95th percentile. A crawl was running on the same laptop during that measurement.

## Code map

| File in `backend/nexus` | Contents |
|---|---|
| `crawler.py`, `robots.py`, `urls.py`, `extract.py`, `dedupe.py` | crawling, robots.txt, URL normal form, HTML to text, SimHash |
| `store.py` | SQLite: pages, links, frontier |
| `analysis.py`, `stemmer.py` | tokenizer, Porter stemmer |
| `segment.py`, `index.py` | file format; writer, commits, merges, snapshots |
| `query.py`, `search.py`, `pagerank.py` | query language, retrieval, ranking |
| `embed.py`, `passages.py`, `semantic.py`, `topics.py` | the model, vectors, search by meaning, subjects |
| `suggest.py`, `snippets.py`, `feedback.py` | spelling, autocomplete, highlighted passages, "More like this" |
| `feeds.py`, `documents.py`, `freshness.py` | sitemaps and feeds, local files, what to visit again |
| `querylog.py`, `ads.py`, `cluster.py` | clicks and experiments, sponsored results, several indexes as one |
| `engine.py`, `api.py` | cache, live reload, HTTP |
| `evaluation.py`, `measures.py`, `models.py`, `tune.py`, `bench.py` | relevance and speed measurements |
| `lab/` | experiments that search does not depend on |

[docs/DESIGN.md](docs/DESIGN.md) explains the decisions, the trade-offs and the known limits.
[docs/COURSE.md](docs/COURSE.md) links the chapters of an information retrieval course to the code.
