"""Local documents: a crawler for folders, and conversion of file formats to text.

Only the folder that is named gets read. Hidden files and folders are skipped, and so
is everything that is not a known document type. Files are opened read-only.
"""

import logging
import os
import re
import shutil
import subprocess
import zipfile
from collections.abc import Iterator
from email.utils import formatdate
from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree

from .analysis import tokenize
from .dedupe import MIN_WORDS, simhash
from .extract import Page, extract
from .store import Store

log = logging.getLogger("nexus.documents")

MAX_BYTES = 50_000_000
MAX_XML = 50_000_000
SKIP = {"node_modules", "__pycache__", "venv", "site-packages"}
# In which part of an Office file the text is, and the tag that ends a paragraph.
_OFFICE = {
    ".docx": (re.compile(r"word/document\.xml$"), "p"),
    ".pptx": (re.compile(r"ppt/slides/slide(\d+)\.xml$"), "p"),
    ".xlsx": (re.compile(r"xl/sharedStrings\.xml$"), "si"),
    ".odt": (re.compile(r"content\.xml$"), "p"),
}


class Unreadable(Exception):
    pass


def _office(path: Path) -> str:
    """These formats are zip files of XML, so the standard library can read them."""
    wanted, paragraph = _OFFICE[path.suffix.lower()]
    texts = []
    with zipfile.ZipFile(path) as archive:
        parts = [(m, info) for info in archive.infolist() if (m := wanted.match(info.filename))]
        parts.sort(key=lambda part: int(part[0][1]) if part[0].groups() else 0)
        for _, info in parts:
            if info.file_size > MAX_XML:
                raise Unreadable("too large when unpacked")
            data = archive.read(info)
            if b"<!ENTITY" in data:
                raise Unreadable("contains XML entities")
            for element in ElementTree.fromstring(data).iter():
                if element.tag.rsplit("}", 1)[-1] == paragraph:
                    texts.append("".join(element.itertext()))
    return "\n".join(texts)


def _pdf(path: Path) -> str:
    """PDF is a page description, not text. Poppler's pdftotext undoes that."""
    tool = shutil.which("pdftotext")
    if not tool:
        raise Unreadable("PDF files need the program pdftotext (from Poppler)")
    command = [tool, "-q", "-enc", "UTF-8", str(path), "-"]
    result = subprocess.run(command, capture_output=True, timeout=120, check=False)
    if result.returncode:
        raise Unreadable("pdftotext could not read it")
    return result.stdout.decode("utf-8", "replace")


def _plain(path: Path) -> str:
    data = path.read_bytes()
    for encoding in ("utf-8-sig", "utf-16" if data[:2] in (b"\xff\xfe", b"\xfe\xff") else "cp1252"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1")


READERS = {
    ".pdf": _pdf,
    ".txt": _plain,
    ".md": _plain,
    ".rst": _plain,
    ".csv": _plain,
    **dict.fromkeys(_OFFICE, _office),
}
TYPES = {*READERS, ".html", ".htm"}


def convert(path: Path) -> Page:
    """Any supported document as a page with a title and plain text."""
    if path.stat().st_size > MAX_BYTES:
        raise Unreadable("too large")
    if path.suffix.lower() in (".html", ".htm"):
        page = extract(path.read_bytes(), path.as_uri())
        page.links = []
        return page
    try:
        text = READERS[path.suffix.lower()](path)
    except (zipfile.BadZipFile, ElementTree.ParseError, subprocess.TimeoutExpired) as error:
        raise Unreadable(str(error) or type(error).__name__) from error
    return Page(title=path.stem.replace("_", " "), text=re.sub(r"\s+", " ", text).strip())


def find(folder: Path) -> Iterator[Path]:
    for root, folders, files in os.walk(folder):
        folders[:] = sorted(f for f in folders if not f.startswith(".") and f.lower() not in SKIP)
        for name in sorted(files):
            path = Path(root, name)
            if not name.startswith((".", "~$")) and path.suffix.lower() in TYPES:
                yield path


def add_folder(store: Store, folder: Path) -> dict[str, int]:
    """Bring the stored copies of a folder up to date, including deleted files."""
    folder = folder.resolve()
    counts = {"stored": 0, "unchanged": 0, "failed": 0, "removed": 0}
    found = set()
    for path in find(folder):
        url = path.as_uri()
        found.add(url)
        try:
            state = path.stat()
            stamp = f"{state.st_mtime_ns}-{state.st_size}"
            if store.validators(url).get("If-None-Match") == stamp:
                counts["unchanged"] += 1
                continue
            page = convert(path)
        except (Unreadable, OSError) as error:
            log.warning("%s: %s", path, error)
            counts["failed"] += 1
            continue
        words = [token.word for token in tokenize(page.text)]
        digest = sha256(" ".join(words).encode()).hexdigest()
        fingerprint = simhash(words) if len(words) >= MIN_WORDS else None
        modified = formatdate(state.st_mtime, usegmt=True)
        copy_of = store.same_content(digest, url)
        store.save_page(url, page, digest, fingerprint, copy_of, stamp, modified)
        counts["stored"] += 1
    for url in store.urls_below(f"{folder.as_uri()}/") - found:
        store.remove_page(url)
        counts["removed"] += 1
    return counts
