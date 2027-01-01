"""HTTP API. Crawling and indexing are command-line jobs on purpose, so nobody can make
the server fetch a URL. The only thing a visitor can write is the query log."""

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated
from xml.sax.saxutils import escape

from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .engine import MAX_RESULTS, Engine

BACKEND = Path(__file__).resolve().parent.parent
FRONTEND = BACKEND.parent / "frontend"
HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
}
# The docs page loads its scripts from a CDN, so only the app itself gets the policy.
APP_POLICY = "default-src 'self'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'"


# The pages other search engines should list. Result pages are not among them: there is no
# end to them, and search engines treat lists of another engine's results as spam.
PUBLIC_PAGES = ("/", "/about.html")
PageIds = Annotated[list[int], Query(max_length=10)]


class Click(BaseModel):
    """A result was opened. Needs a JSON body, which other sites cannot send unasked."""

    query_id: int
    rank: int


def default_data_dir() -> Path:
    return Path(os.environ.get("NEXUS_DATA_DIR") or BACKEND / "data")


def create_app(data_dir: Path | None = None) -> FastAPI:
    # From the settings, not from the request: a visitor chooses what its Host header says.
    # Render sets the second name by itself.
    public_url = os.environ.get("NEXUS_PUBLIC_URL") or os.environ.get("RENDER_EXTERNAL_URL") or ""
    public_url = public_url.strip().rstrip("/")

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.engine = Engine(data_dir or default_data_dir())
        yield
        app.state.engine.close()

    app = FastAPI(
        title="Nexus Search Engine",
        description="A custom search engine built from scratch",
        version="1.0.0",
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers.update(HEADERS)
        if request.url.path not in ("/docs", "/redoc"):
            response.headers["Content-Security-Policy"] = APP_POLICY
        path = request.url.path
        if path not in PUBLIC_PAGES or "q" in request.query_params:
            if path.startswith("/api/") or path == "/":
                response.headers["X-Robots-Tag"] = "noindex"
        elif public_url:
            response.headers["Link"] = f'<{public_url}{path}>; rel="canonical"'
        return response

    # Plain `def` endpoints: FastAPI runs them in a thread pool, off the event loop.
    @app.get("/api/search")
    def search(
        request: Request,
        q: Annotated[str, Query(min_length=1, max_length=300)],
        page: Annotated[int, Query(ge=1, le=MAX_RESULTS)] = 1,
        size: Annotated[int, Query(ge=1, le=50)] = 10,
        like: PageIds = [],  # noqa: B006 (FastAPI copies defaults)
        unlike: PageIds = [],  # noqa: B006
        x_nexus_session: Annotated[str, Header(pattern=r"^[a-zA-Z0-9-]{0,40}$")] = "",
    ) -> dict:
        return request.app.state.engine.search(
            q, page, size, like=tuple(like), unlike=tuple(unlike), session=x_nexus_session
        )

    @app.get("/api/related")
    def related(
        request: Request, q: Annotated[str, Query(min_length=1, max_length=300)]
    ) -> list[str]:
        return request.app.state.engine.related(q)

    @app.post("/api/click", status_code=204)
    def click(request: Request, click: Click) -> None:
        log = request.app.state.engine.log
        if log and not log.click(click.query_id, click.rank):
            raise HTTPException(404, "no such result")

    @app.get("/api/suggest")
    def suggest(
        request: Request, q: Annotated[str, Query(min_length=1, max_length=100)]
    ) -> list[str]:
        return request.app.state.engine.suggest(q)

    @app.get("/api/topics")
    def topics(request: Request) -> list[str]:
        return request.app.state.engine.topics()

    @app.get("/api/stats")
    def stats(request: Request) -> dict:
        return request.app.state.engine.stats()

    @app.get("/api/health")
    def health(request: Request) -> dict:
        documents = request.app.state.engine.view().snapshot.num_docs
        return {"status": "ok", "service": "Nexus API", "documents": documents}

    @app.get("/robots.txt", include_in_schema=False)
    def robots() -> PlainTextResponse:
        lines = ["User-agent: *", "Disallow: /api/"]
        if public_url:
            lines += ["", f"Sitemap: {public_url}/sitemap.xml"]
        return PlainTextResponse("\n".join(lines) + "\n")

    @app.get("/sitemap.xml", include_in_schema=False)
    def sitemap() -> Response:
        if not public_url:
            raise HTTPException(404, "set NEXUS_PUBLIC_URL to the address of this site")
        urls = "".join(f"<url><loc>{escape(public_url + p)}</loc></url>" for p in PUBLIC_PAGES)
        space = "http://www.sitemaps.org/schemas/sitemap/0.9"
        xml = f'<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="{space}">{urls}</urlset>\n'
        return Response(xml, media_type="application/xml")

    if FRONTEND.is_dir():
        app.mount("/", StaticFiles(directory=FRONTEND, html=True), name="frontend")
    return app
