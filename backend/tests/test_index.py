import random

import pytest

from nexus.index import MERGE_FACTOR, IndexLocked, IndexWriter, Snapshot, read_manifest
from nexus.query import parse
from nexus.search import Ranking, Searcher
from nexus.segment import PostingsReader

WORDS = [f"w{chr(97 + i // 26)}{chr(97 + i % 26)}x" for i in range(120)]


def random_docs(rng, count):
    def text(low, high):
        # Skewed, so some words have thousands of postings and some very few.
        return " ".join(
            WORDS[int(len(WORDS) * rng.random() ** 2.5)] for _ in range(rng.randint(low, high))
        )

    return [
        {"title": text(1, 4), "headings": text(0, 5), "body": text(1, 60)} for _ in range(count)
    ]


def dump(snapshot):
    """Logical content: (term, external id) -> positions, for live documents."""
    content = {}
    for segment in snapshot.segments:
        for term, info in segment.terms():
            assert segment.lookup(term) == info
            for doc, positions in PostingsReader(segment, info).postings():
                if doc not in segment.deleted:
                    content[term, segment.doc_ids[doc]] = positions
    return content


def search(directory, text, **options):
    result = Searcher(Snapshot(directory)).search(parse(text), 1000, **options)
    return [hit.doc_id for hit in result.hits]


@pytest.fixture
def small(tmp_path):
    with IndexWriter(tmp_path) as writer:
        writer.add(
            1, {"title": "Event loop", "body": "The event loop runs tasks"}, "docs.python.org"
        )
        writer.add(2, {"title": "Loops", "body": "A loop over every event"}, "python.org")
        writer.add(3, {"title": "Sockets", "body": "Networking with sockets"}, "example.com")
        writer.commit()
    return tmp_path


def test_postings_survive_disk_and_merging(tmp_path):
    docs = random_docs(random.Random(1), 700)
    with IndexWriter(tmp_path / "one", flush_docs=10_000) as writer:
        for i, doc in enumerate(docs):
            writer.add(i, doc)
        writer.commit()
    with IndexWriter(tmp_path / "many", flush_docs=40) as writer:
        for i, doc in enumerate(docs):
            writer.add(i, doc)
        writer.commit()
    one, many = Snapshot(tmp_path / "one"), Snapshot(tmp_path / "many")
    assert len(one.segments) == 1
    assert len(many.segments) < 700 / 40
    assert dump(one) == dump(many)
    assert one.average_lengths == many.average_lengths


@pytest.mark.parametrize("seed", range(6))
def test_wand_equals_exhaustive_scoring(tmp_path, seed):
    """Pruning is an optimization: results must be identical, scores included."""
    rng = random.Random(seed)
    with IndexWriter(tmp_path, flush_docs=900) as writer:
        for i, doc in enumerate(random_docs(rng, 3000)):
            writer.add(i, doc)
        for i in rng.sample(range(3000), 200):
            writer.delete(i)
        writer.commit()
    snapshot = Snapshot(tmp_path)
    snapshot.ranks = {i: rng.random() for i in range(3000)}
    searcher = Searcher(snapshot, Ranking(rerank_depth=10))
    saved = 0
    for _ in range(40):
        text = " ".join(rng.choices(WORDS, k=rng.randint(1, 6)))
        if rng.random() < 0.3:
            text += f" -{rng.choice(WORDS)}"
        fast = searcher.search(parse(text), 10)
        slow = searcher.search(parse(text), 10, pruning=False)
        assert [(h.doc_id, h.score) for h in fast.hits] == [(h.doc_id, h.score) for h in slow.hits]
        assert fast.scored <= slow.scored
        saved += slow.scored - fast.scored
    assert saved > 0


def test_phrases_and_filters(small):
    assert search(small, '"event loop"') == [1]
    assert search(small, '"loop event"') == []
    assert search(small, "event loop") == [1, 2]
    assert search(small, "event -tasks") == [2]
    assert search(small, 'event -"event loop"') == [2]
    assert search(small, "loop +every") == [2]
    assert search(small, "intitle:event") == [1]
    assert search(small, "missing") == search(small, "+missing loop") == []


def test_site_filter_includes_subdomains(small):
    assert sorted(search(small, "site:python.org loop")) == [1, 2]
    assert search(small, "site:docs.python.org loop") == [1]
    assert search(small, "loop -site:docs.python.org") == [2]
    assert search(small, "site:example.com") == [3]
    assert search(small, "site:thon.org loop") == []


def test_update_and_delete(small):
    with IndexWriter(small) as writer:
        writer.add(1, {"title": "Coroutines", "body": "await"})
        writer.add(1, {"title": "Generators", "body": "yield"})  # twice in one batch
        writer.delete(3)
        writer.commit()
    assert search(small, '"event loop"') == search(small, "coroutines") == []
    assert search(small, "generators") == [1]
    assert search(small, "sockets") == []
    assert Snapshot(small).num_docs == 2


def test_uncommitted_work_is_invisible(small):
    with IndexWriter(small, flush_docs=1) as writer:
        writer.add(9, {"title": "Ghost", "body": "never committed"})
        assert search(small, "ghost") == []
    # As after a crash: an unused segment is on disk, and the next commit removes it.
    assert search(small, "ghost") == []
    assert len(list(small.glob("seg-*"))) > len(read_manifest(small)["segments"])
    with IndexWriter(small) as writer:
        writer.commit()
    assert len(list(small.glob("seg-*"))) == len(read_manifest(small)["segments"])


def test_rebuild_is_invisible_until_commit(small):
    with IndexWriter(small) as writer:
        writer.clear()
        writer.add(7, {"title": "New event", "body": ""})
        assert search(small, "event") == [1, 2]
        writer.commit()
    assert search(small, "event") == [7]


def test_old_snapshot_keeps_working_during_changes(small):
    old = Searcher(Snapshot(small))
    with IndexWriter(small) as writer:
        writer.clear()
        writer.commit()
    assert [hit.doc_id for hit in old.search(parse("sockets")).hits] == [3]


def test_segment_count_stays_small(tmp_path):
    for i in range(40):
        with IndexWriter(tmp_path) as writer:
            writer.add(i, {"body": f"common {WORDS[i]}"})
            writer.commit()
    snapshot = Snapshot(tmp_path)
    assert snapshot.num_docs == 40
    assert len(snapshot.segments) <= 3 * MERGE_FACTOR
    assert sorted(search(tmp_path, "common")) == list(range(40))


def test_only_one_writer(small):
    with IndexWriter(small), pytest.raises(IndexLocked):
        IndexWriter(small)
    IndexWriter(small).__exit__()


def test_corruption_is_detected(small):
    segment = Snapshot(small).segments[0]
    assert segment.verify() == []
    path = segment.path / "docs.bin"
    data = bytearray(path.read_bytes())
    data[0] ^= 1
    path.write_bytes(data)
    assert segment.verify() == ["docs.bin"]


def test_empty_index(tmp_path):
    with IndexWriter(tmp_path) as writer:
        writer.commit()
    assert search(tmp_path, "anything") == []
