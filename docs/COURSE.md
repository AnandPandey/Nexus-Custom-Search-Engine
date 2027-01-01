# The course in this project

Topics of *Search Engines: Information Retrieval in Practice* (Croft, Metzler, Strohman) and chapter 6 of
*Introduction to Information Retrieval* (Manning, Raghavan, Schütze), with the file that implements each
one and a way to see it work. Files are in `backend/nexus`; run the commands in `backend`, where
`nexus` stands for `python -m nexus`. `lab` commands are experiments: search does not use them.

## Chapters 1 and 2: architecture

| Topic | Where | See it |
|---|---|---|
| Text acquisition, transformation, index creation | `crawler.py`, `extract.py`, `index.py` | `nexus crawl`, `nexus index` |
| Document store | `store.py` | `nexus stats` |
| User interaction, ranking, evaluation | `query.py`, `search.py`, `evaluation.py` | `nexus search`, `nexus eval` |
| Classifying pages by subject | `topics.py` | search `cricket topic:sports` |
| Query log | `querylog.py` | `nexus log` |

## Chapter 3: crawling

| Topic | Where | See it |
|---|---|---|
| Frontier, politeness, threads | `crawler.py` | `test_one_request_at_a_time_with_a_delay` |
| robots.txt | `robots.py` | `test_robots_rules` |
| Sitemaps; RSS and Atom feeds with their time to live | `feeds.py` | `nexus crawl URL --sitemaps` |
| Conditional requests | `store.py` `validators` | `nexus crawl --refresh-days 7` |
| Freshness against age, Poisson model of changes | `freshness.py` | `nexus freshness`, `nexus crawl --refresh 500` |
| Focused crawling | `semantic.py` `about` | `nexus crawl URL --topic "cricket"` |
| Distributed crawling by hash of the host | `cluster.py` `shard_of` | `nexus crawl URL --shard 0/2` |
| Desktop crawl and conversion (Word, PowerPoint, Excel, PDF) | `documents.py` | `nexus add FOLDER` |
| Character encodings | `extract.py`, `documents.py` | `test_extract` |
| Compressed page storage | `store.py` | |
| TREC Web format | `lab/trec.py` | `nexus export pages.trec` |
| Exact and near duplicates, SimHash | `dedupe.py` | `test_near_duplicates` |
| Finding the content block by tag density | `extract.py` `content_block` | `test_main_text_without_semantic_tags` |

## Chapter 4: processing text

| Topic | Where | See it |
|---|---|---|
| Zipf's law, Heaps' law, frequent phrases | `lab/textstats.py` | `nexus lab text` |
| Estimating result and collection size | `lab/textstats.py` | `nexus lab estimate tropical fish water` |
| Tokenizing, stopwords | `analysis.py` | |
| Porter stemmer; dictionary stemmer in the style of Krovetz | `stemmer.py`, `lab/krovetz.py` | `nexus lab stemming` |
| Phrases by word positions | `search.py` | search `"event loop"` |
| Document structure: fields, anchor text | `index.py`, `pipeline.py` | `nexus eval` (BM25F row) |
| PageRank; links marked nofollow | `pagerank.py`, `extract.py` | `test_pagerank` |
| Hidden keyword stuffing | `extract.py` | `test_hidden_text_is_ignored` |

## Chapter 5: indexes

| Topic | Where | See it |
|---|---|---|
| Inverted lists with counts, positions and fields | `segment.py` | |
| Delta encoding, unary, Elias-gamma and -delta, v-byte | `lab/codecs.py` | `nexus lab compression` |
| Skipping | `segment.py` (blocks), `search.py` (Block-Max WAND) | `nexus bench` |
| Merging, updates, delete list | `index.py` | `test_index.py` |
| MapReduce indexing | `lab/mapreduce.py` | `nexus lab mapreduce india` |
| Document-at-a-time; term-at-a-time | `search.py`; `models.py` | `nexus eval --models FILE` |
| Distribution by document, with a director | `cluster.py` `Director` | `test_shards_answer_like_one_index` |
| Result cache | `engine.py` | search the same words twice |

## Chapter 6: queries and interfaces

| Topic | Where | See it |
|---|---|---|
| Spelling: edit distance, noisy channel with context, Soundex, run-on words | `suggest.py` | search `dictionry` |
| Stem classes split by co-occurrence | `lab/associations.py` `refine` | `nexus lab stemming` |
| Dice, mutual information, EMIM, chi-squared | `lab/associations.py` | `nexus lab associations tropical` |
| Relevance feedback (Rocchio) | `feedback.py` | ⋮ beside a result, "More like this" |
| Pseudo-relevance feedback | `evaluation.py` | `nexus eval` |
| Related searches, query suggestions | `feedback.py`, `querylog.py` | below the results |
| Snippets; fallback when no word matches | `snippets.py`, `engine.py` | search `capital of india` |
| Advertising: bid, click rate, relevance, second price | `ads.py` | add `data/ads.json` |
| Sites' variety in the results | `search.py` `_diversify` | `nexus eval` |
| Local search | `engine.py` `near` | search `temple near:delhi` |

## Chapter 7 and Manning chapter 6: ranking

| Topic | Where | See it |
|---|---|---|
| Boolean retrieval, proximity, filters | `query.py` | search `cats OR dogs`, `"tropical fish"~5` |
| Vector space: tf, idf, log and bounded tf, cosine, pivoted length | `models.py` | `nexus eval --models FILE` |
| Weighted zone scoring | `models.py` `zones` | `nexus eval --models FILE` |
| BM25 and BM25F | `search.py` | ⋮ "Why this result?" |
| Combining evidence | `search.py` `_rerank`, `tune.py` | `nexus tune FILES` |

## Chapter 8: evaluation

| Topic | Where | See it |
|---|---|---|
| Precision, recall, F, average precision, MRR, DCG, nDCG | `measures.py` | `test_measures.py` has the book's examples |
| Interpolated precision at 11 recall levels | `measures.py` | `nexus eval FILE` |
| Pooling | `evaluation.py` `pool` | `nexus pool "tea ceremony"` |
| Paired t-test | `measures.py` | last column of `nexus eval` |
| Kendall's tau, preferences | `measures.py` | `test_measures.py` |
| Cross-validation | `tune.py` | `nexus tune FILES` |
| Clicks: deviation, skip above and skip next | `querylog.py` | `nexus log` |
| Online testing | `engine.py` `_variant` | set `NEXUS_EXPERIMENT={"pagerank": 1.0}` |
| Efficiency | `bench.py` | `nexus bench`, `nexus stats` |

## What the measurements said

Textbook methods are not improvements everywhere. These were built, measured and left off:

- **Pseudo-relevance feedback** made results clearly worse on both question sets. Most questions here
  look for one page, and the added words pull the ranking towards the pages around it.
- **Cosine similarity** did worst of the serious models (nDCG 0.09 and 0.14). Dividing by the length of the
  document favours stubs, and pivoted length, which was invented to fix that, does help a lot.
- **Bounded tf-idf**, the simplest model that limits repeated words, beat BM25F on general questions
  (0.833 against 0.746) and lost on the Python ones (0.709 against 0.774). One test set proves little.
- **The penalty for repeated sites** never helped. One encyclopedia often holds the best answers.
- **Gamma codes** need about a quarter of the space of our columns, but decoding them bit by bit in Python is slow.

Two laws do hold on this crawl of 15 million sampled words. Rank times probability stays between 0.05 and
0.12, and the vocabulary grows as 6.2 x words^0.67.

## Not built

- **Part-of-speech tagging and named entities.** They need labelled training text or another model.
- **Language models for ranking** (query likelihood). BM25F fills that place.
- **Question answering.** Results are pages; nothing extracts the answer.
- **Personalization.** The log deliberately does not know who is searching.
- **Cross-language search.** The stemmer and the model only know English.
- **Crawling the deep web** behind forms and scripts.
