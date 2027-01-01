"""The small public copy, and the scripts that pack and download it."""

import importlib.util
import json
import sqlite3
from pathlib import Path

import pytest

from nexus.engine import Engine
from nexus.extract import Page
from nexus.pipeline import build_index
from nexus.publish import choose, publish
from nexus.store import Store

DEPLOY = Path(__file__).resolve().parents[2] / "deploy"


def script(name):
    spec = importlib.util.spec_from_file_location(name, DEPLOY / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def data(tmp_path):
    store = Store(tmp_path / "data" / "nexus.db")
    for site, count in (("open.test", 8), ("small.test", 2), ("closed.test", 5)):
        for i in range(count):
            text = f"tea leaves number{i} from {site}"
            page = Page(title=f"Tea {site} {i}", text=text, links=[(f"https://{site}/0", "tea")])
            store.save_page(f"https://{site}/{i}", page, text, None, None, None, None)
    build_index(store, tmp_path / "data" / "index")
    store.close()
    return tmp_path


def test_only_open_sites_and_every_one_of_them(data):
    sites = ["open.test", "small.test"]
    chosen = choose(data / "data", 6, sites)
    assert len(chosen) == 6
    made = publish(data / "data", data / "public", 6, sites, None)
    assert made["pages"] == 6
    database = sqlite3.connect(data / "public" / "nexus.db")
    hosts = [host for (host,) in database.execute("SELECT host FROM pages")]
    assert set(hosts) == set(sites)
    for table in ("links", "frontier"):
        assert database.execute(f"SELECT COUNT(*) FROM {table}").fetchone() == (0,)
    database.close()
    engine = Engine(data / "public")
    assert engine.search("tea")["total"] == 6
    engine.close()
    with pytest.raises(FileExistsError):
        publish(data / "data", data / "public", 6, sites, None)


def test_wanted_pages_come_first(data):
    wanted = [
        "https://open.test/7",
        "https://closed.test/1",
        "https://nowhere.test/",
        "https://open.test/7",
    ]
    store = Store(data / "data" / "nexus.db")
    page = store.resolver()["https://open.test/7"]
    store.close()
    sites = ["open.test", "small.test"]
    assert choose(data / "data", 1, sites, wanted) == [page]
    chosen = choose(data / "data", 6, sites, wanted)
    assert page in chosen and len(set(chosen)) == 6


def test_pack_and_fetch(data, monkeypatch):
    publish(data / "data", data / "public", 6, ["open.test"], None)
    (data / "public" / "model").mkdir()
    (data / "public" / "queries.db").write_text("private")
    pack, fetch = script("pack_data"), script("fetch_data")
    monkeypatch.setattr(pack, "__file__", str(data / "pack_data.py"))
    monkeypatch.setattr(pack, "PART", 1000)
    pack.main(data / "public", (data / "parts").as_uri())
    assert len(list((data / "parts").iterdir())) > 1
    fetch.main(data / "data.json", data / "server")
    assert sorted(path.name for path in (data / "server").iterdir()) == [
        "index",
        "model",
        "nexus.db",
    ]

    config = json.loads((data / "data.json").read_text("utf-8"))
    (data / "data.json").write_text(json.dumps({**config, "sha256": "0" * 64}), "utf-8")
    with pytest.raises(SystemExit, match="checksum"):
        fetch.main(data / "data.json", data / "other")


def test_build_without_data(tmp_path):
    script("fetch_data").main(tmp_path / "data.json", tmp_path / "server")
    assert list((tmp_path / "server").iterdir()) == []
