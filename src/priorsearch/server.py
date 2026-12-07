"""MCP server with one tool, `prior_search`, over HTTP (resident service) or stdio (spawned by a client).

HTTP mode also serves plain JSON at /search and /health. Both modes keep the model and vectors in
memory and re-sync the index in a background thread every `reindex_seconds` (only changed files
are re-embedded). In stdio mode stdout carries the protocol, so logs go to stderr.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Annotated

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from typing_extensions import TypedDict  # pydantic needs this one on Python < 3.12

from priorsearch import store
from priorsearch.embed import load_encoder
from priorsearch.search import MAX_QUERY_CHARS, MAX_RESULTS, TOP_FILES, TOP_KEYWORD, TOP_TOPICS, Searcher
from priorsearch.settings import Settings

log = logging.getLogger("priorsearch")
INSTRUCTIONS = (
    "Local search over this repository's research records (notes, experiment logs, registry, code). "
    "Use it to check whether an idea was already tried before running it again. "
    "Returns a reading list, never a verdict: open the originals."
)


class TopicHit(TypedDict):
    topic: str
    dirs: list[str]
    score: float


class FileHit(TypedDict):
    path: str
    lines: list[int]
    kind: str
    score: float
    excerpt: str


class SearchResult(TypedDict):
    """The tool's output schema (published in tools/list)."""

    query: str
    topics: list[TopicHit]
    files: list[FileHit]
    keyword: list[FileHit]
    note: str


Count = Annotated[int, Field(ge=0, le=MAX_RESULTS)]


class Service:
    def __init__(self, settings: Settings, encode: store.Encode | None = None) -> None:
        self.settings = settings
        self.encode = encode or load_encoder(settings)
        self.searcher = Searcher(settings, self.encode)
        self.last_sync: dict = {}
        self._sync_lock = threading.Lock()

    def sync(self) -> dict:
        if not self._sync_lock.acquire(blocking=False):
            return {"status": "busy"}
        try:
            started = time.time()
            stats = store.update(self.settings, self.encode)
            self.searcher.reload()
            stats["seconds"] = round(time.time() - started, 1)
            stats["at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            self.last_sync = stats
            log.info("sync %s", {k: v for k, v in stats.items() if k != "errors"})
            return stats
        finally:
            self._sync_lock.release()

    def loop(self) -> None:
        while True:
            try:
                self.sync()
            except (OSError, RuntimeError, ValueError) as error:  # keep serving on a failed sync
                log.error("sync failed: %s: %s", type(error).__name__, error)
            time.sleep(self.settings.reindex_seconds)


def _search_route(service: Service):
    async def search(request: Request) -> Response:
        params = request.query_params
        try:
            ks = [
                int(params.get(name, default))
                for name, default in (("k_topics", TOP_TOPICS), ("k_files", TOP_FILES), ("k_keyword", TOP_KEYWORD))
            ]
            return JSONResponse(service.searcher.search(params.get("q", ""), *ks))
        except ValueError as error:
            return JSONResponse({"error": str(error)}, status_code=400)

    return search


def build_app(service: Service) -> MCPServer:
    mcp = MCPServer("priorsearch", instructions=INSTRUCTIONS)

    @mcp.tool(
        title="Search prior work",
        annotations=ToolAnnotations(read_only_hint=True, idempotent_hint=True, open_world_hint=False),
    )
    def prior_search(
        query: Annotated[
            str,
            Field(
                min_length=1,
                max_length=MAX_QUERY_CHARS,
                description="The idea or hypothesis in plain words, any language.",
            ),
        ],
        k_topics: Annotated[Count, Field(description="How many research folders to return.")] = TOP_TOPICS,
        k_files: Annotated[Count, Field(description="How many files to return (best chunk each).")] = TOP_FILES,
        k_keyword: Annotated[Count, Field(description="How many exact keyword (BM25) hits.")] = TOP_KEYWORD,
    ) -> SearchResult:
        """Find prior work in this repository that may already cover a hypothesis (any language).

        Returns topics (one per research folder), files (best chunk per file) and exact keyword hits.
        Scores are uncalibrated similarities: open the originals before calling something new or a duplicate.
        """
        try:
            return service.searcher.search(query, k_topics, k_files, k_keyword)  # type: ignore[return-value]
        except ValueError as error:  # bad input the model can fix: show it the message
            raise ToolError(str(error)) from error

    @mcp.custom_route("/health", methods=["GET"])
    async def health(request: Request) -> Response:
        # root lets a client refuse a service that indexes a different repository on the same port.
        body = {"status": "ok", "root": str(service.settings.root), **service.searcher.stats()}
        return JSONResponse({**body, "last_sync": service.last_sync})

    mcp.custom_route("/search", methods=["GET"])(_search_route(service))
    return mcp


def serve(settings: Settings, transport: str = "http", encode: store.Encode | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")  # stderr
    service = Service(settings, encode)
    threading.Thread(target=service.loop, name="priorsearch-sync", daemon=True).start()
    app = build_app(service)
    if transport == "stdio":
        app.run(transport="stdio")
    else:
        app.run(transport="streamable-http", host=settings.host, port=settings.port, json_response=True)
