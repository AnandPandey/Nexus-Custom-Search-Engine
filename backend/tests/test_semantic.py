"""Search by meaning, with a stand-in for the model: tests must not need a download."""

import numpy as np
import pytest

from nexus.embed import DIMENSIONS, FILES, QUERY_PREFIX, WordPiece, download, load
from nexus.engine import Engine
from nexus.extract import Page
from nexus.passages import PER_PAGE, WORDS, passages
from nexus.pipeline import build_index
from nexus.semantic import METHOD, VectorIndex
from nexus.store import Store

CONCEPTS = {"car": 0, "automobile": 0, "vehicle": 0, "doctor": 1, "physician": 1, "banana": 2}


class FakeEmbedder:
    """Knows a few synonyms; every other word is meaningless to it."""

    def __init__(self):
        self.embedded = 0

    def passages(self, texts):
        self.embedded += len(texts)
        matrix = np.zeros((len(texts), DIMENSIONS), np.float32)
        for row, text in enumerate(texts):
            for word in text.lower().replace(".", " ").split():
                matrix[row, CONCEPTS.get(word, 3)] += 1 if word in CONCEPTS else 0.01
        return matrix / np.linalg.norm(matrix, axis=1, keepdims=True).clip(1e-9)

    def query(self, text):
        return self.passages([text])[0]


PAGES = {
    "https://a.test/auto": ("Automobile", "An automobile has four wheels"),
    "https://a.test/doc": ("Physician", "A physician heals people"),
    "https://b.test/car": ("Car parks", "Where to leave a car in town"),
    "https://b.test/fruit": ("Fruit", "A banana is yellow"),
}


def save(store, url, title, text):
    page = Page(title=title, text=text, headings=title)
    return store.save_page(url, page, f"{title}{text}", None, None, None, None)


@pytest.fixture
def world(tmp_path):
    store, embedder = Store(tmp_path / "nexus.db"), FakeEmbedder()
    for url, (title, text) in PAGES.items():
        save(store, url, title, text)
    build_index(store, tmp_path / "index", embedder=embedder)
    yield tmp_path, store, embedder
    store.close()


@pytest.fixture
def engine(world):
    engine = Engine(world[0], embedder=world[2])
    yield engine
    engine.close()


def found(engine, text):
    return [hit["url"].rsplit("/", 1)[1] for hit in engine.search(text)["results"]]


def test_finds_a_page_without_any_query_word(engine):
    assert found(engine, "doctor") == ["doc"]
    assert found(engine, "car") == ["car", "auto"]  # the one that says it comes first
    response = engine.search("doctor")
    assert response["total"] == 1
    hit = response["results"][0]
    assert hit["features"]["bm25f"] == 0 and hit["features"]["meaning"] > 0
    assert hit["score"] == pytest.approx(sum(hit["features"].values()), abs=1e-3)
    assert hit["snippet"][0]["text"] == "A physician heals people"


def test_filters_bind_pages_found_by_meaning(engine):
    # A site filter lists the whole site, best match first.
    assert found(engine, "car site:b.test") == ["car"]
    assert found(engine, "car -wheels") == ["car"]
    assert found(engine, "car -site:b.test") == ["auto"]
    assert found(engine, "+car vehicle") == ["car"]


def test_unrelated_words_find_nothing(engine):
    assert found(engine, "zzzzqqqq") == []


def test_spelling_is_corrected_before_guessing_by_meaning(world):
    path, store, embedder = world
    # The misspelt word is unknown to both; only a second page makes the real one credible.
    save(store, "https://b.test/more", "Hospital", "Ask your physician")
    build_index(store, path / "index", embedder=embedder)
    engine = Engine(path, embedder=embedder)
    response = engine.search("physicain")
    assert response["corrected_to"] == "physician"
    assert found(engine, "physicain")[0] == "doc"
    engine.close()


def test_only_new_and_changed_pages_are_embedded(world):
    path, store, embedder = world
    embedder.embedded = 0
    assert build_index(store, path / "index", embedder=embedder)["embedded"] == 0
    save(store, "https://b.test/fruit", "Fruit", "A doctor eats an apple")
    store.remove_page("https://a.test/doc")
    assert build_index(store, path / "index", embedder=embedder)["embedded"] == 1
    assert embedder.embedded == 1
    assert len(store.vectors(METHOD)) == 3
    engine = Engine(path, embedder=embedder)
    assert found(engine, "physician") == ["fruit"]
    engine.close()


def test_works_without_the_model(world):
    engine = Engine(world[0])
    assert found(engine, "doctor") == []
    assert "meaning" not in engine.search("car")["results"][0]["features"]
    engine.close()


def test_nearest_agrees_with_a_plain_loop():
    rng = np.random.default_rng(1)
    pages = []
    for doc in range(200):
        matrix = rng.normal(size=(rng.integers(1, 5), DIMENSIONS))
        matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
        pages.append((doc * 3, matrix.astype(np.float16)))
    query = rng.normal(size=DIMENSIONS).astype(np.float32)
    query /= np.linalg.norm(query)
    closeness = VectorIndex([(doc, m.tobytes()) for doc, m in pages]).closeness(query)
    expected = {doc: m.astype(np.float32) @ query for doc, m in pages}
    order = sorted((d for d in expected if d % 2), key=lambda d: -expected[d].max())[:20]
    assert closeness.nearest(20, -1.0, lambda doc: doc % 2 == 1) == order
    for doc, cosines in expected.items():
        assert closeness.of(doc) == (pytest.approx(cosines.max(), abs=1e-5), cosines.argmax())
    assert closeness.of(1) == (0.0, None)


def test_passages_skip_menus_and_keep_the_title():
    prose = "The city is on the river and it was the seat of the old kings. "
    menu = "Afrikaans Deutsch Polski Suomi Svenska " * 60
    result = passages("Delhi", menu + "Contents. " + prose * 60)
    assert len(result) == PER_PAGE
    assert all(text.startswith("Delhi. The city") for text in result)
    assert all(text.endswith("old kings.") for text in result)
    assert all(len(text.split()) <= WORDS + 1 for text in result)
    assert passages("Table", "1 2 3") == ["Table. 1 2 3"]
    assert passages("Empty", "") == ["Empty. "]


def test_wordpiece():
    words = "[UNK] [CLS] [SEP] un ##aff ##able cafe , _ \u4e2d \u6587".split()
    tokenizer = WordPiece(words)
    ids = {word: i for i, word in enumerate(words)}

    def encode(text, **options):
        return [words[i] for i in tokenizer.encode(text, **options)][1:-1]

    assert encode("Unaffable, CAF\u00c9") == ["un", "##aff", "##able", ",", "cafe"]
    assert encode("\u4e2d\u6587 a_b") == ["\u4e2d", "\u6587", "[UNK]", "_", "[UNK]"]
    assert encode("x" * 101) == ["[UNK]"]
    short = tokenizer.encode("cafe " * 50, limit=10)
    assert len(short) == 10 and short[-1] == ids["[SEP]"]


def test_a_changed_model_file_is_refused(tmp_path, monkeypatch):
    class Response:
        content = b"something else"

        def raise_for_status(self):
            pass

    monkeypatch.setattr("nexus.embed.requests.get", lambda url, timeout: Response())
    with pytest.raises(ValueError, match="checksum"):
        download(tmp_path)
    assert not any((tmp_path / name).exists() for name in FILES)
    assert load(tmp_path) is None
    assert QUERY_PREFIX.endswith(" ")
