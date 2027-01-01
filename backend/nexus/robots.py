"""robots.txt rules as RFC 9309 defines them.

The standard library parser does not understand wildcards and takes the first rule
that matches instead of the most specific one, so it can allow what a site forbids.
"""

import re
from urllib.parse import quote, urlsplit


def _normal(path: str) -> str:
    return quote(path, safe="/%:@!$&'()*+,;=~-._?")


def _compile(pattern: str) -> re.Pattern[str]:
    anchored = pattern.endswith("$")
    parts = _normal(pattern.removesuffix("$")).split("*")
    return re.compile(".*".join(re.escape(part) for part in parts) + ("$" if anchored else ""))


class Robots:
    def __init__(self, text: str = "", agent: str = "nexusbot"):
        groups: dict[str, list[tuple[str, str]]] = {}
        names: list[str] = []
        in_rules = True
        sitemaps: list[str] = []
        for line in text.removeprefix("\ufeff").splitlines():
            name, separator, value = line.split("#", 1)[0].partition(":")
            name, value = name.strip().lower(), value.strip()
            if not separator:
                continue
            if name == "user-agent":
                if in_rules:  # several user-agent lines in a row share one group
                    names, in_rules = [], False
                names.append(value.lower())
                groups.setdefault(value.lower(), [])
            elif name == "sitemap":
                sitemaps.append(value)
            elif name in ("allow", "disallow", "crawl-delay"):
                in_rules = True
                for group in names:
                    groups[group].append((name, value))
        rules = groups.get(agent, groups.get("*", []))
        self.delay = 0.0
        self.sitemaps = sitemaps  # these lines belong to no group
        self._rules: list[tuple[int, bool, re.Pattern[str]]] = []
        for name, value in rules:
            if name == "crawl-delay":
                try:
                    self.delay = max(0.0, float(value))
                except ValueError:
                    continue
            elif value:  # an empty "Disallow:" allows everything
                self._rules.append((len(value), name == "allow", _compile(value)))

    def allows(self, url: str) -> bool:
        parts = urlsplit(url)
        path = _normal((parts.path or "/") + (f"?{parts.query}" if parts.query else ""))
        matches = [(size, allow) for size, allow, rule in self._rules if rule.match(path)]
        # The longest rule wins; "allow" wins a tie.
        return max(matches, default=(0, True))[1]
