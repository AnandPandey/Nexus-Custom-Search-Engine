"""Command line: python -m nexus <command>"""

import argparse
import json
import logging
import shutil
import sys
import time
from pathlib import Path

from . import embed
from .api import default_data_dir
from .crawler import CrawlConfig, Crawler
from .documents import add_folder
from .engine import Engine
from .freshness import refresh_order, summary
from .index import IndexLocked, Snapshot
from .lab import trec
from .lab.commands import EXPERIMENTS, NEED_WORDS
from .pipeline import build_index
from .querylog import QueryLog
from .querylog import report as query_report
from .semantic import about
from .store import Store


def shard(text: str) -> tuple[int, int]:
    number, _, count = text.partition("/")
    if not (number.isdigit() and count.isdigit() and int(number) < int(count)):
        raise SystemExit("error: --shard looks like 0/4, 1/4, 2/4 or 3/4")
    return int(number), int(count)


def main() -> int:
    parser = argparse.ArgumentParser(prog="nexus", description="Nexus search engine")
    parser.add_argument("--data", type=Path, default=default_data_dir(), help="data folder")
    commands = parser.add_subparsers(dest="command", required=True)

    crawl = commands.add_parser("crawl", help="fetch pages; without seeds, continue the last crawl")
    crawl.add_argument("seeds", nargs="*")
    crawl.add_argument("--max-pages", type=int, default=500)
    crawl.add_argument("--max-depth", type=int, default=5)
    crawl.add_argument("--workers", type=int, default=8)
    crawl.add_argument("--delay", type=float, default=1.0, help="seconds between hits on a host")
    crawl.add_argument("--scope", action="append", default=[], help="only URLs with this prefix")
    crawl.add_argument("--max-per-host", type=int, help="most URLs to take from one host")
    crawl.add_argument("--exclude", default="", help="regex of URLs to ignore")
    crawl.add_argument("--seed-file", type=Path, help="file with one seed URL per line")
    crawl.add_argument("--processes", type=int, default=0, help="parse pages in N processes")
    crawl.add_argument("--refresh-days", type=float, help="fetch pages older than this again")

    crawl.add_argument("--refresh", type=int, metavar="N", help="revisit the N most outdated pages")
    crawl.add_argument("--sitemaps", action="store_true", help="also use the sites' sitemaps")
    crawl.add_argument("--topic", help="keep only pages about this (needs the model)")
    crawl.add_argument("--shard", metavar="I/N", help="be crawler I of N; each takes its own hosts")

    add = commands.add_parser("add", help="store the documents of a local folder")
    add.add_argument("folder", type=Path)

    index = commands.add_parser("index", help="index new and changed pages")
    index.add_argument("--full", action="store_true", help="rebuild everything")

    commands.add_parser("model", help="download the model for search by meaning (34 MB)")

    search = commands.add_parser("search", help="search from the terminal")
    search.add_argument("query", nargs="+")
    search.add_argument("-n", type=int, default=10)

    commands.add_parser("stats", help="index and crawl numbers")
    commands.add_parser("freshness", help="how outdated the stored pages are likely to be")
    commands.add_parser("log", help="what was searched, and which results were opened")

    export = commands.add_parser("export", help="write all pages to one file in TREC format")
    export.add_argument("file", type=Path)
    commands.add_parser("verify", help="check the index files against their checksums")

    serve = commands.add_parser("serve", help="run the API and the web page")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)

    evaluate = commands.add_parser("eval", help="measure relevance on judged queries")
    evaluate.add_argument("file", type=Path)
    evaluate.add_argument("--models", action="store_true", help="also the classic models")

    small = commands.add_parser("publish", help="make a small copy of the data for a public server")
    small.add_argument("folder", type=Path, help="a new or empty folder")
    small.add_argument("--pages", type=int, default=4000)
    small.add_argument(
        "--first", type=Path, action="append", default=[], help="a file of URLs to always include"
    )

    pooling = commands.add_parser("pool", help="list pages to judge for new test queries")
    pooling.add_argument("queries", nargs="+")

    lab = commands.add_parser("lab", help="experiments: text statistics, compression, ...")
    lab.add_argument("experiment", choices=EXPERIMENTS)
    lab.add_argument("words", nargs="*")

    tuning = commands.add_parser("tune", help="choose ranking weights by cross-validation")
    tuning.add_argument("files", type=Path, nargs="+")

    bench = commands.add_parser("bench", help="time retrieval on a synthetic collection")
    bench.add_argument("--docs", type=int, default=20000)

    args = parser.parse_args()
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")  # piped output on Windows is not by default
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")

    if args.command == "crawl":
        store = Store(args.data / "nexus.db")
        if args.refresh_days is not None:
            count = store.requeue_older_than(time.time() - args.refresh_days * 86400)
            print(f"{count} pages queued for refresh")
        if args.refresh:
            # PageRank tells which outdated pages matter most.
            urls, ranks = store.urls(), Snapshot(args.data / "index").ranks
            importance = {urls[i]: rank for i, rank in ranks.items() if i in urls}
            oldest = refresh_order(store.visits(), importance)[: args.refresh]
            print(f"{store.requeue(oldest)} pages queued for refresh")
        store.requeue(store.feeds_due())
        relevance = None
        if args.topic:
            if not (embedder := embed.load(args.data / "model")):
                print("error: --topic needs the model; run: nexus model")
                return 1
            relevance = about(args.topic, embedder)
        config = CrawlConfig(
            args.max_pages,
            args.max_depth,
            args.workers,
            args.delay,
            tuple(args.scope),
            args.max_per_host,
            args.exclude,
            args.processes,
            sitemaps=args.sitemaps,
            shard=shard(args.shard) if args.shard else (0, 1),
            relevance=relevance,
        )
        if args.seed_file:
            args.seeds += args.seed_file.read_text(encoding="utf-8").split()
        print(json.dumps(Crawler(store, config).run(args.seeds), indent=2))
    elif args.command == "add":
        if not args.folder.is_dir():
            print(f"error: {args.folder} is not a folder")
            return 1
        print(json.dumps(add_folder(Store(args.data / "nexus.db"), args.folder), indent=2))
        print("now run: nexus index")
    elif args.command == "index":
        try:
            store, embedder = Store(args.data / "nexus.db"), embed.load(args.data / "model")
            counts = build_index(store, args.data / "index", full=args.full, embedder=embedder)
            print(json.dumps(counts, indent=2))
        except IndexLocked as error:
            print(f"error: {error}")
            return 1
    elif args.command == "model":
        embed.download(args.data / "model")
        print("the model is ready; now run: nexus index")
    elif args.command == "search":
        response = Engine(args.data).search(" ".join(args.query), size=args.n)
        for i, hit in enumerate(response["results"], start=1):
            print(f"{i:2}. {''.join(part['text'] for part in hit['title'])}  [{hit['score']}]")
            print(f"    {hit['url']}\n    {''.join(part['text'] for part in hit['snippet'])}\n")
        print(f"{len(response['results'])} shown, {response['took_ms']} ms")
    elif args.command == "stats":
        print(json.dumps(Engine(args.data).stats(), indent=2))
    elif args.command == "freshness":
        state = summary(Store(args.data / "nexus.db").visits())
        print(f"{state.pages} pages, {state.fresh:.0%} expected to be up to date")
        print(f"mean expected age {state.age:.2f} days")
    elif args.command == "log":
        print(query_report(QueryLog(args.data / "queries.db")))
    elif args.command == "export":
        store = Store(args.data / "nexus.db")
        with args.file.open("w", encoding="utf-8", newline="\n") as file:
            file.writelines(trec.write(store.all_pages()))
        print(f"wrote {args.file}")
    elif args.command == "verify":
        bad = [f"{s.name}/{f}" for s in Snapshot(args.data / "index").segments for f in s.verify()]
        print("\n".join(f"corrupt: {name}" for name in bad) or "index is intact")
        return 1 if bad else 0
    elif args.command == "serve":
        import uvicorn

        from .api import create_app

        uvicorn.run(create_app(args.data), host=args.host, port=args.port)
    elif args.command == "eval":
        from .evaluation import report

        print(report(args.data, args.file, models=args.models))
    elif args.command == "publish":
        from .publish import OPEN_SITES, publish

        model = args.data / "model"
        wanted = [url for file in args.first for url in file.read_text("utf-8").split()]
        try:
            made = publish(
                args.data, args.folder, args.pages, list(OPEN_SITES), embed.load(model), wanted
            )
        except FileExistsError as error:
            print(f"error: {error}")
            return 1
        if model.exists():
            shutil.copytree(model, args.folder / "model")
        print(json.dumps(made, indent=2))
    elif args.command == "pool":
        from .evaluation import pool

        print(json.dumps(pool(args.data, args.queries), indent=2))
    elif args.command == "lab":
        if args.experiment in NEED_WORDS and not args.words:
            print(f"error: {args.experiment} needs one or more words")
            return 1
        print(EXPERIMENTS[args.experiment](args.data, args.words))
    elif args.command == "tune":
        from .tune import tune

        print(tune(args.data, args.files))
    elif args.command == "bench":
        from .bench import run

        print(run(args.docs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
