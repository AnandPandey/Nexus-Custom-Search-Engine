"""The TREC Web format: many documents in one file, as research collections use."""

import re
from collections.abc import Iterable, Iterator

_DOC = re.compile(
    r"<DOC>\s*<DOCNO>(.*?)</DOCNO>\s*<DOCHDR>\s*(.*?)\s*</DOCHDR>\n(.*?)\n</DOC>", re.DOTALL
)


def write(pages: Iterable[dict]) -> Iterator[str]:
    for page in pages:
        # The closing tag must not occur in the text, or a reader would stop there.
        text = page["body"].replace("</DOC>", "")
        yield (
            f"<DOC>\n<DOCNO>NEXUS-{page['id']:08}</DOCNO>\n<DOCHDR>\n{page['url']}\n</DOCHDR>\n"
            f"{page['title']}\n{text}\n</DOC>\n"
        )


def read(text: str) -> Iterator[tuple[str, str, str]]:
    """(document number, URL, text)"""
    for match in _DOC.finditer(text):
        yield match[1].strip(), match[2].splitlines()[0], match[3]
