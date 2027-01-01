"""Where pages come from: sitemaps, feeds, folders, and which pages to visit again."""

import gzip
import math
import zipfile

import pytest

from nexus.documents import add_folder, convert
from nexus.extract import content_block, extract
from nexus.feeds import parse_listing, unpack
from nexus.freshness import DAY, change_rate, expected_age, refresh_order, summary
from nexus.lab import trec
from nexus.store import Store

SITEMAP = b"""<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
  <url><loc>https://a.test/one</loc><lastmod>2008-01-15</lastmod></url>
  <url><loc>https://a.test/two</loc><lastmod>sometime</lastmod></url>
</urlset>"""
RSS = b"""<rss version="2.0"><channel><title>News</title><ttl>30</ttl>
  <item><title>x</title><link>https://a.test/n1</link>
  <pubDate>Tue, 19 Jun 2008 05:17:00 GMT</pubDate></item></channel></rss>"""
ATOM = b"""<feed xmlns="http://www.w3.org/2005/Atom"><entry>
  <link rel="self" href="https://a.test/self"/><link href="https://a.test/e1"/>
  <updated>2024-05-01T10:00:00Z</updated></entry></feed>"""


def test_sitemaps_and_feeds():
    pages = parse_listing(SITEMAP).pages
    assert [url for url, _ in pages] == ["https://a.test/one", "https://a.test/two"]
    assert pages[0][1] is not None
    assert pages[1][1] is None
    rss = parse_listing(RSS)
    assert (rss.pages[0][0], rss.ttl) == ("https://a.test/n1", 30)
    assert parse_listing(ATOM).pages[0][0] == "https://a.test/e1"
    index = b"<sitemapindex><sitemap><loc>https://a.test/s.xml.gz</loc></sitemap></sitemapindex>"
    assert parse_listing(index).listings == ["https://a.test/s.xml.gz"]
    assert parse_listing(b"<html><body>hi</body></html>") is None
    assert parse_listing(b"not xml <") is None


def test_listings_cannot_exhaust_memory():
    bomb = b'<!DOCTYPE x [<!ENTITY a "aaaa">]><urlset><url><loc>&a;</loc></url></urlset>'
    assert parse_listing(bomb) is None
    assert unpack(gzip.compress(SITEMAP), 10_000) == SITEMAP
    with pytest.raises(ValueError, match="too large"):
        unpack(gzip.compress(b"a" * 100_000), 10_000)


def test_expected_age_and_change_rate():
    # The textbook's example: one change a week, last visit a week ago.
    assert expected_age(1 / 7, 7) == pytest.approx(7 / math.e)  # about 2.6 days
    assert expected_age(1 / 7, 14) > expected_age(1 / 7, 7)
    assert change_rate(0, 0, 0) == pytest.approx(1 / 30)
    # Changed at each of 10 daily visits: more than one change a day is likely.
    assert change_rate(10, 10, 10) > 1
    assert change_rate(10, 0, 10) == pytest.approx(0)
    assert 0.05 < change_rate(10, 1, 10) < 0.2


def test_refresh_order():
    now = 100 * DAY
    steady = ("steady", 10, 0, now - 30 * DAY, now - 20 * DAY)
    lively = ("lively", 10, 8, now - 30 * DAY, now - 20 * DAY)
    recent = ("recent", 10, 8, now - 11 * DAY, now - 0.1 * DAY)
    assert refresh_order([steady, recent, lively], {}, now) == ["lively", "recent", "steady"]
    # Importance counts too.
    assert refresh_order([lively, recent], {"recent": 1e9}, now)[0] == "recent"
    state = summary([steady, lively], now)
    assert state.fresh == pytest.approx(0.5, abs=0.01)
    assert summary([], now).pages == 0


def office(path, name, xml):
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(name, xml)


def test_folder_of_documents(tmp_path):
    folder = tmp_path / "docs"
    (folder / ".hidden").mkdir(parents=True)
    (folder / ".hidden" / "secret.txt").write_text("secret")
    (folder / "notes.txt").write_text("Plain notes about tea", encoding="utf-8")
    (folder / "page.html").write_text("<title>Web</title><p>Some page text</p>", encoding="utf-8")
    (folder / "photo.jpg").write_bytes(b"\xff\xd8")
    (folder / "broken.docx").write_bytes(b"this is no zip file")
    office(
        folder / "my_essay.docx",
        "word/document.xml",
        '<w:document xmlns:w="w"><w:p><w:r><w:t>Hel</w:t></w:r><w:r><w:t>lo</w:t></w:r></w:p>'
        "<w:p><w:r><w:t>World</w:t></w:r></w:p></w:document>",
    )
    with zipfile.ZipFile(folder / "talk.pptx", "w") as archive:
        for number in (10, 2, 1):
            xml = f'<s xmlns:a="a"><a:p><a:t>slide{number}</a:t></a:p></s>'
            archive.writestr(f"ppt/slides/slide{number}.xml", xml)

    essay = convert(folder / "my_essay.docx")
    assert (essay.title, essay.text) == ("my essay", "Hello World")
    assert convert(folder / "talk.pptx").text == "slide1 slide2 slide10"

    store = Store(tmp_path / "nexus.db")
    assert add_folder(store, folder) == {"stored": 4, "unchanged": 0, "failed": 1, "removed": 0}
    assert not any("secret" in url for url in store.urls().values())
    (folder / "notes.txt").unlink()
    assert add_folder(store, folder) == {"stored": 0, "unchanged": 3, "failed": 1, "removed": 1}
    store.close()


def test_main_text_without_semantic_tags():
    menu = "".join(f'<li><a href="/{i}">Item</a></li>' for i in range(30))
    story = "<div>" + "<p>" + "The tea was hot and the day was long. " * 20 + "</p></div>"
    block = content_block(f"<ul>{menu}</ul>{story}<ul>{menu}</ul>")
    assert block.startswith("The tea was hot")
    assert "Item" not in block
    page = extract(f"<body><ul>{menu}</ul>{story}</body>".encode(), "https://a.test/")
    assert "Item" not in page.text
    assert len(page.links) == 30  # the links still count


def test_hidden_text_is_ignored():
    body = '<p>Visible</p><p style="display: none">cheap pills</p><p hidden>casino</p>'
    page = extract(f"<body>{body}</body>".encode(), "https://a.test/")
    assert page.text == "Visible"


def test_trec_round_trip():
    page = {"id": 7, "url": "https://a.test/x", "title": "T", "body": "text </DOC> more"}
    (found,) = trec.read("".join(trec.write([page])))
    assert found == ("NEXUS-00000007", "https://a.test/x", "T\ntext  more")
