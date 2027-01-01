# Design notes

Why Nexus is built the way it is, what each choice costs, and what would change at a larger scale.

## Crawler (`crawler.py`)

**Frontier.** One queue per host, plus a heap of hosts ordered by the time each may be contacted
again. A worker takes the earliest ready host, and that host is not available to others until the
request ends and its delay passes. Politeness therefore follows from the data structure: there is
never more than one connection to a host, however many workers run.

**robots.txt** has its own parser (`robots.py`). Python's built-in one ignores wildcards and uses the
first matching rule instead of the most specific, so it would fetch pages that sites forbid.

**Threads fetch, processes parse.** Waiting for the network suits threads. Parsing HTML is CPU work, and
Python threads share one core for that, so wide crawls hand it to a pool of processes.

**Redirects and canonical links are not followed in place.** The target is queued as a new URL and the
old one is stored as an alias. The target then goes through the same robots, scope, address and delay
checks as any link, and the link graph resolves aliases, so PageRank is not split between copies.

**Links are untrusted input.** Before each request the host is resolved, and non-public addresses are
refused, so a page cannot link the crawler to an internal service. One gap remains: DNS could answer
differently between the check and the connection. Closing it needs connecting to the checked IP.

**Duplicates.** Identical text is found by hash. Near-identical text is found by SimHash: fingerprints
at most 3 bits apart count as copies. With 4 bands of 16 bits, two such fingerprints must share a whole
band (3 differences cannot touch 4 bands), so only pages sharing a band are compared.

**Resuming.** URL states are in SQLite. Stop the crawl at any time; the same command continues it.

## Index (`segment.py`, `index.py`)

**Segments.** An inverted index is expensive to update in place, so segments are never modified.
New documents make a new segment, a delete marks a document in the manifest, and an update is both.
When 4 segments have a similar size they are merged, so a document is rewritten O(log N) times.

**Commit.** `manifest.json` lists the live segments and is replaced atomically. A reader sees the
old index or the new one, never a mix. After a crash there may be unused files, which the next
commit removes. A full rebuild uses the same mechanism, so it needs no downtime.

**Encoding.** Postings are in blocks of 128 documents. Each column is stored as gaps in the smallest
of 1, 2 or 4 bytes. Varints would be smaller, but decoding them takes a Python loop per byte, while
fixed-width columns decode in C. In C++ the choice would be SIMD bit-packing.

**Filters are postings.** `site:python.org` is a term that every page of that host contains, so the
filter needs no separate structure.

## Ranking (`search.py`)

**BM25F, not BM25 per field.** Term frequencies are weighted and length-normalized per field, added up,
and only then saturated. Summing separate BM25 scores would reward a word for appearing in many
fields more than its frequency justifies.

**Block-Max WAND.** Each block stores its highest term frequencies and shortest field lengths. These
give an upper bound on any score in the block. If the bounds of the current blocks cannot beat the
100th best score so far, the blocks are skipped without being decoded.

Storing those *inputs* rather than a maximum score matters: the average document length changes as
documents are added, which would make a stored score wrong. It also lets weights change without
reindexing. `test_wand_equals_exhaustive_scoring` checks on random indexes that results and scores
are identical to scoring everything.

**Two phases.** Proximity needs word positions, which are expensive to read. Only the best 100
candidates get them. The price is that a page outside those 100 cannot be rescued by proximity.

**PageRank** is used on a log scale from 0 to 1, because raw values follow a power law.

**The weights are chosen by cross-validation**, including how strongly long pages are held back. The
usual value, b = 0.75, was a mistake here: encyclopedia articles are long because they are thorough, and
they lost to stubs. With 0.3 the best pages came back.

**Filters narrow, they never add.** `cricket topic:sports` lists pages about cricket within sports. Topic
and place filters are sets of page ids; language, type and date are terms in the index.

## Learning from the user (`feedback.py`, `querylog.py`)

"More like this" is Rocchio's algorithm twice: new words join the query with small weights, and its vector
moves towards the marked pages. The marks are in the page address, so the server keeps no state.

Clicks are biased towards the top, so they are never used as judgments. The log compares each click rate
with the usual rate at that rank, and compares ranking variants shown to different sessions. Nothing in
the ranking changes by itself. Suggestions come from the log only if two sessions made the same search, so
one person's private search is not shown to others.

## Search by meaning (`embed.py`, `passages.py`, `semantic.py`)

Word search cannot find a page that says "myocardial infarction" for "heart attack". So passages are
also stored as vectors from a small pre-trained model (BGE-small, 384 numbers each), and the query is
compared with them by angle.

**The model is the one part not built here.** Training one needs far more text and hardware than this
project has. Around it, the tokenizer (WordPiece), passage selection, storage, search and blending are
part of Nexus. It runs on the CPU and sends nothing to any service. Its download is pinned by checksum.

**Passages, not pages.** A page is represented by up to 4 passages of its first real prose, and scores as
its best one. Passages are whole sentences. The first version cut every 80 words, which mixed fact
tables into the text and placed "Western India" closer to "capital of india" than Delhi.

**Words and meaning complement each other.** The 50 closest pages join the 100 best by words. All of them
then get the same features, with closeness as one more. Names, codes and exact phrases stay with the word
index, where vectors are weak. Closeness is scaled by the highest BM25 score the query allows, so
the balance is the same for short and long queries. Filters and exclusions apply to both sources.

**Exact search.** Comparing with every passage is one matrix product and has perfect recall. HNSW would add
a structure to build, update and tune, and pays off from around a million passages.

**Updates.** A vector's version names the model, the method and the page's content hash. Indexing embeds
only pages whose version differs, saves after each batch, and can be stopped at any time.

## Serving (`engine.py`, `api.py`)

A `View` holds one index generation and is never modified. When the manifest changes, one thread
builds a new view and swaps the reference; running requests finish on the old one. The cache key
contains the generation, so there is no cache invalidation to get wrong.

Crawling is a command-line job, so a visitor cannot make the server fetch URLs. The one thing a visitor
can write is the query log. It takes JSON only, which another site cannot send without permission.
Snippets are sent as text parts with a highlight flag, never as HTML, so a crawled page cannot inject
script into the results.

## Known limits

- Stemming and stopwords are English only. Languages written without spaces are not segmented.
- Pages that need JavaScript to show their text are not rendered.
- The anchor text of an unchanged page is refreshed only by `index --full`.
- The model knows English only, and sees only the start of a page. Facts far down in a long article are
  found by words alone.
- Results are pages, not answers: nothing extracts "New Delhi" from the text.
- Word counts for spelling still include deleted pages until a full rebuild.
- `after:` and `before:` use the date the server sends. Wikipedia sends the date it last rendered a page, so
  almost everything there looks new.
- Topics are guessed from a short description of each one, and every page gets exactly one. They have not
  been measured.
- Comparing the whole matrix of vectors needs all of them in memory.
- One machine. There is no rate limiting in the API; put a reverse proxy in front of it.

## Scaling further

1. **More queries:** segments are immutable, so copy them to read replicas.
2. **More documents:** split by document. `cluster.py` shows how: each shard returns its top k and a
   director merges them. Document frequencies are shared, or the scores would not be comparable. It runs
   in one process today; the missing part is a network call.
3. **Larger crawls:** `--shard` assigns hosts to crawlers by hash, which keeps politeness local. They share
   one database file now; separate machines would need a database server.
4. **Speed:** port the WAND loop and block decoding to Rust or C++. The file format can stay.
5. **Many more vectors:** use an HNSW index and store one byte per number instead of four.

## Questions to be ready for

- *Why not Elasticsearch?* To understand what it does. The segment, merge and commit design here is the
  same idea as Lucene's.
- *What happens if the process dies during indexing?* See Commit. The write lock is an SQLite
  transaction, which the operating system releases.
- *How do you know pruning is correct?* The bound is never below the real score, and the randomized test
  compares it with exhaustive scoring.
- *Was pruning worth it?* See the benchmark in the README: far fewer documents scored, but little time
  saved in pure Python, since each skip decision costs about as much as scoring a document.
- *Why not vectors only?* They blur exact things: names, versions, error codes. See the two question sets in
  the README.
- *What was the best optimization?* Found by profiling, not by guessing: the re-ranker decoded the
  positions of 128 documents to read one. Decoding only that one halved query time.
- *How do you know the ranking is good?* `nexus eval` measures it with and without each signal.
