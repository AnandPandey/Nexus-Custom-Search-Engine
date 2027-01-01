const form = document.querySelector("#form");
const input = document.querySelector("#q");
const main = document.querySelector("#main");
const box = document.querySelector(".box");
const topics = document.querySelector("#topics");
const clear = document.querySelector("#clear");
const suggestions = document.querySelector("#suggestions");
const SIZE = 10;
const HOME_TITLE = document.title;
const FEATURES = {
  bm25f: "Words in the page (BM25F)",
  pagerank: "Links from other pages (PageRank)",
  proximity: "Query words close together",
  title_match: "Title match",
  meaning: "Close in meaning",
  feedback: "Like the results you picked",
  diversity: "More from the same site",
};

// A random number for this tab. It ties clicks to searches in the local query log.
let session = sessionStorage.getItem("session");
if (!session) {
  session = Array.from(crypto.getRandomValues(new Uint32Array(3)), (n) => n.toString(36)).join("-");
  sessionStorage.setItem("session", session);
}

/** Build an element. Strings become text nodes, so page content is never parsed as HTML. */
function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
}

const highlighted = (parts) => parts.map((p) => (p.hit ? el("mark", {}, p.text) : p.text));

async function get(path, params, options) {
  const response = await fetch(`${path}?${new URLSearchParams(params)}`, options);
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  return response.json();
}

/** `marks` are the results marked as relevant or not, as ["like" | "unlike", id] pairs. */
function address(q, page = 1, marks = []) {
  const params = new URLSearchParams([["q", q], ...marks]);
  if (page > 1) params.set("page", page);
  return `/?${params}`;
}

function go(...where) {
  history.pushState(null, "", address(...where));
  render();
}

/** A link that loads its results in place, unless it is opened in a new tab. */
function searchLink(label, q, page, marks) {
  const node = el("a", { href: address(q, page, marks) }, label);
  node.addEventListener("click", (event) => {
    if (event.ctrlKey || event.metaKey || event.shiftKey) return;
    event.preventDefault();
    go(q, page, marks);
    scrollTo(0, 0);
  });
  return node;
}

/** "https://a.org/b/c_d" as "https://a.org › b › c d", and a badge with a steady colour. */
function siteLine(url) {
  const { origin, hostname, pathname } = new URL(url);
  const host = hostname.replace(/^www\./, "") || "local file";
  const steps = pathname.split("/").filter(Boolean).map((step) => {
    try {
      return decodeURIComponent(step).replaceAll("_", " ");
    } catch {
      return step; // not valid percent-encoding
    }
  });
  // "en.wikipedia.org" gets a W, not an E.
  const name = host.split(".").at(-2) ?? host;
  const hue = [...host].reduce((sum, letter) => (sum * 31 + letter.codePointAt(0)) % 360, 7);
  const badge = el("span", { className: "badge", ariaHidden: "true" }, name[0].toUpperCase());
  badge.style.background = `hsl(${hue} 45% 40%)`;
  return el(
    "a",
    { className: "site", href: url },
    badge,
    el(
      "div",
      { className: "where" },
      el("div", {}, host),
      el("div", { className: "address" }, [hostname ? origin : "file", ...steps].join(" \u203a ")),
    ),
  );
}

function why(hit, q, marks) {
  const score = `Why this result? Score ${hit.score.toFixed(2)}`;
  const panel = el("div", { className: "panel" }, el("strong", {}, score));
  for (const [name, value] of Object.entries(hit.features)) {
    const meter = el("meter", { max: hit.score, value: Math.max(0, value), ariaLabel: FEATURES[name] });
    panel.append(el("span", {}, FEATURES[name]), meter, el("span", {}, value.toFixed(2)));
  }
  const others = marks.filter(([, id]) => id !== String(hit.id)).slice(-9);
  const mark = (label, kind) => {
    const active = marks.some(([k, id]) => k === kind && id === String(hit.id));
    const button = el("button", { type: "button", ariaPressed: String(active) }, label);
    button.addEventListener("click", () => {
      go(q, 1, active ? others : [...others, [kind, String(hit.id)]]);
      scrollTo(0, 0);
    });
    return button;
  };
  panel.append(
    el("div", { className: "marks" }, mark("More like this", "like"), mark("Not relevant", "unlike")),
  );
  const dots = el("summary", { ariaLabel: "Why this result?", title: "Why this result?" }, "\u22ee");
  return el("details", { className: "why" }, dots, panel);
}

function logClick(query_id, rank) {
  if (query_id === null) return;
  const headers = { "Content-Type": "application/json" };
  const body = JSON.stringify({ query_id, rank });
  // keepalive: the request survives leaving the page.
  fetch("/api/click", { method: "POST", headers, body, keepalive: true }).catch(() => {});
}

function resultCard(hit, rank, q, marks, query_id) {
  const card = el(
    "article",
    { className: "result" },
    siteLine(hit.url),
    el("h2", {}, el("a", { href: hit.url }, ...highlighted(hit.title))),
    el("p", {}, ...highlighted(hit.snippet)),
    why(hit, q, marks),
  );
  for (const link of card.querySelectorAll("a")) {
    link.addEventListener("click", () => logClick(query_id, rank));
  }
  return card;
}

const sponsored = (ad) =>
  el(
    "article",
    { className: "result sponsored" },
    el("strong", {}, "Sponsored"),
    el("h2", {}, el("a", { href: ad.url, rel: "sponsored nofollow" }, ad.title)),
    el("p", {}, ad.text),
  );

function pager(q, data, marks) {
  const pages = Math.ceil(data.available / data.size);
  if (pages < 2) return [];
  const link = (label, page) => searchLink(label, q, page, marks);
  const nav = el("nav", { className: "pager", ariaLabel: "Result pages" });
  if (data.page > 1) nav.append(link("Previous", data.page - 1));
  for (let page = 1; page <= pages; page++) {
    const current = el("span", { ariaCurrent: "page" }, String(page));
    nav.append(page === data.page ? current : link(String(page), page));
  }
  if (data.page < pages) nav.append(link("Next", data.page + 1));
  return [nav];
}

function notice(q, data, marks) {
  const notes = data.notes.map((note) => el("p", { className: "notice" }, note));
  if (marks.length) {
    const count = marks.length === 1 ? "one result" : `${marks.length} results`;
    const undo = searchLink("Show the original order", q);
    notes.push(el("p", { className: "notice" }, `Adjusted to what you said about ${count}. `, undo));
  }
  const other = data.corrected_to ?? data.did_you_mean;
  if (!other) return notes;
  const link = searchLink(other, other);
  const text = data.corrected_to
    ? ["Showing results for ", link, `. Nothing matches “${q}”.`]
    : ["Did you mean: ", link];
  return [...notes, el("p", { className: "notice" }, ...text)];
}

/** Arrives after the results, because it reads the best pages. */
async function related(q, signal) {
  const searches = await get("/api/related", { q }, { signal }).catch(() => []);
  if (signal.aborted || !searches.length) return;
  const items = searches.map((other) => el("li", {}, searchLink(other, other)));
  const section = el("section", { className: "related" }, el("h2", {}, "Related searches"), el("ul", {}, ...items));
  const nav = main.querySelector(".pager");
  if (nav) nav.before(section);
  else main.append(section);
}

function show(q, data, marks) {
  if (!data.results.length) {
    const text = `Nothing in the index matches “${q}”. Try fewer or different words.`;
    main.replaceChildren(...notice(q, data, marks), el("p", {}, text));
    return;
  }
  const total = data.total.toLocaleString();
  const count = data.total_is_exact ? total : `About ${total}`;
  const unit = data.total === 1 ? "result" : "results";
  const seconds = (data.took_ms / 1000).toFixed(2);
  main.replaceChildren(
    el("p", { className: "meta" }, `${count} ${unit} (${data.cached ? "from cache" : `${seconds} seconds`})`),
    ...notice(q, data, marks),
    ...data.sponsored.map(sponsored),
    ...data.results.map((hit, i) => resultCard(hit, i + 1, q, marks, data.query_id)),
    ...pager(q, data, marks),
  );
}

const TOPIC = /(^|\s)topic:(\S+)/i;
let topicNames = [];

/** The row of subjects above the results. Each one adds or replaces topic: in the query. */
function showTopics(q) {
  const active = q.match(TOPIC)?.[2].toLowerCase() ?? "";
  const words = q.replace(TOPIC, " ").trim();
  topics.hidden = !q || !topicNames.length;
  topics.replaceChildren(
    ...["", ...topicNames].map((name) => {
      const label = name ? name[0].toUpperCase() + name.slice(1) : "All";
      const link = searchLink(label, name ? `${words} topic:${name}`.trim() : words || q);
      if (name === active) link.ariaCurrent = "true";
      return link;
    }),
  );
}

let pending;

async function render() {
  const params = new URLSearchParams(location.search);
  const q = (params.get("q") ?? "").trim();
  const page = Math.max(1, Number.parseInt(params.get("page"), 10) || 1);
  const marks = [...params].filter(([name]) => name === "like" || name === "unlike");
  pending?.abort();
  input.value = q;
  clear.hidden = !q;
  offer([]);
  showTopics(q);
  document.body.classList.toggle("home", !q);
  document.title = q ? `${q} - Nexus` : HOME_TITLE;
  if (!q) {
    main.replaceChildren();
    return;
  }
  const request = (pending = new AbortController());
  try {
    const query = [["q", q], ["page", page], ["size", SIZE], ...marks];
    const options = { signal: request.signal, headers: { "X-Nexus-Session": session } };
    const data = await get("/api/search", query, options);
    show(q, data, marks);
    if (data.results.length && page === 1) related(data.corrected_to ?? q, request.signal);
  } catch (error) {
    if (error.name === "AbortError") return; // a newer search replaced this one
    const text = "The search server did not answer. Check that it is running, then search again.";
    main.replaceChildren(el("p", {}, text));
  }
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  const q = input.value.trim();
  if (!q) return;
  input.blur();
  go(q);
});
document.querySelector("#first").addEventListener("click", async () => {
  const q = input.value.trim();
  if (!q) return input.focus();
  try {
    const { results } = await get("/api/search", { q, size: 1 });
    if (results.length) location.assign(results[0].url);
    else go(q);
  } catch {
    go(q); // shows the error message
  }
});
clear.addEventListener("click", () => {
  input.value = "";
  clear.hidden = true;
  offer([]);
  input.focus();
});
// A click elsewhere closes an open "Why this result?" panel or the palette menu.
document.addEventListener("click", ({ target }) => {
  for (const open of document.querySelectorAll(".why[open], .popup[open]")) {
    if (!open.contains(target)) open.open = false;
  }
});
addEventListener("popstate", render);

// Suggestions are buttons, so Tab walks through them and Enter picks one.
let timer;

function offer(titles) {
  clearTimeout(timer);
  const lens = document.querySelector(".lens");
  suggestions.replaceChildren(
    ...titles.map((title) => {
      const pick = el("button", { type: "button" }, lens.cloneNode(true), el("span", {}, title));
      pick.addEventListener("click", () => go(title));
      return el("li", {}, pick);
    }),
  );
  suggestions.hidden = !titles.length;
  box.classList.toggle("open", titles.length > 0);
}

input.addEventListener("input", () => {
  clearTimeout(timer);
  const q = input.value.trim();
  clear.hidden = !input.value;
  if (!q) return offer([]);
  timer = setTimeout(async () => {
    try {
      const titles = await get("/api/suggest", { q: q.slice(0, 100) });
      // Ignore an answer to older text, or one that arrives after leaving the box.
      if (input.value.trim() === q && document.activeElement === input) offer(titles);
    } catch {
      // Suggestions are optional; searching works without them.
    }
  }, 120);
});
box.addEventListener("focusout", ({ relatedTarget }) => {
  if (!box.contains(relatedTarget)) offer([]);
});

render();
get("/api/topics", {})
  .then((names) => {
    topicNames = names;
    showTopics(input.value.trim());
  })
  .catch(() => {});
get("/api/stats", {})
  .then(({ index, logging }) => {
    document.querySelector("#logging").hidden = !logging;
    document.querySelector("#count").textContent = index.documents
      ? `Searching ${index.documents.toLocaleString()} pages.`
      : "The index is empty. Crawl a site first: python -m nexus crawl <url>";
  })
  .catch(() => {});
