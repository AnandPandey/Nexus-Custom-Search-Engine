"""URL canonicalization, so that one page has one identity."""

import re
from urllib.parse import parse_qsl, quote, urlencode, urljoin, urlsplit, urlunsplit

MAX_URL_LENGTH = 1024
MAX_QUERY_PARAMS = 6  # faceted navigation can generate endless combinations
_TRACKING = re.compile(r"^(utm_.*|gclid|fbclid|msclkid|mc_[ce]id|ref_src|igshid)$", re.I)
_BINARY = re.compile(
    r"\.(png|jpe?g|gif|svg|webp|ico|css|js|json|xml|pdf|zip|gz|bz2|xz|tar|tgz|whl|exe|msi|dmg"
    r"|mp[34]|webm|ogg|woff2?|ttf|epub|docx?|xlsx?|pptx?|inv|txt)$",
    re.I,
)


def canonicalize(url: str, base: str | None = None, *, listing: bool = False) -> str | None:
    """The normal form of a URL, or None if it is not a page worth crawling.

    `listing` also allows the file types of sitemaps and feeds.
    """
    try:
        parts = urlsplit(urljoin(base, url.strip()) if base else url.strip())
        host, port = (parts.hostname or "").rstrip("."), parts.port
        host = host.encode("idna").decode() if not host.isascii() else host
    except ValueError:
        return None
    if parts.scheme not in ("http", "https") or not host:
        return None
    if ":" in host:
        host = f"[{host}]"
    if port and port != {"http": 80, "https": 443}[parts.scheme]:
        host = f"{host}:{port}"
    # urljoin leaves the dots of an absolute URL alone, so resolve its path by itself.
    # The "/." keeps a path that starts with "//" from being read as a host.
    path = urlsplit(urljoin("http://x/", f"/.{parts.path or '/'}")).path or "/"
    path = quote(path, safe="/%:@!$&'()*+,;=~-._")
    params = [
        (key, value)
        for key, value in parse_qsl(parts.query, keep_blank_values=True)
        if not _TRACKING.match(key)
    ]
    if listing and path.lower().endswith((".xml", ".gz")):
        pass
    elif len(params) > MAX_QUERY_PARAMS or _BINARY.search(path):
        return None
    result = urlunsplit((parts.scheme, host, path, urlencode(sorted(params)), ""))
    return result if len(result) <= MAX_URL_LENGTH else None


def host_of(url: str) -> str:
    return urlsplit(url).hostname or ""
