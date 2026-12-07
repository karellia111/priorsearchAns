"""Crossref discovery only: metadata is never mistaken for having read a paper."""

from __future__ import annotations

import html
import re
import time
from collections.abc import Callable
from urllib.parse import urlencode

from priorsearch.workflow.storage import digest, now, request_json

ENDPOINT = "https://api.crossref.org/works"
ROWS_PER_QUERY = 6
MAX_QUERIES = 4
MAX_QUERY_CHARS = 500
TEXT_CHARS = 4_500
# Crossref's public pool answers HTTP 429 to back-to-back queries: space them, retry a 429 after these
# waits. A server Retry-After wins over the backoff, capped.
QUERY_SPACING_SECONDS = 1.5
RETRY_BACKOFF_SECONDS = (2.0, 4.0, 8.0)
RETRY_AFTER_MAX_SECONDS = 30.0
HTTP_TOO_MANY_REQUESTS = 429


def _paper(item: dict) -> dict:
    title = " ".join(item.get("title", []))
    doi = item.get("DOI", "")
    abstract = html.unescape(re.sub(r"<[^>]+>", " ", item.get("abstract", "")))
    return {
        "id": "paper-" + digest(doi or title)[:16],
        "title": title,
        "doi": doi,
        "url": "https://doi.org/" + doi if doi else item.get("URL", ""),
        "text": (title + "\n" + abstract)[:TEXT_CHARS],
        "kind": "paper_metadata",
        "evidence_level": "abstract" if abstract else "title_only",
        "published": item.get("published", {}).get("date-parts", []),
        "full_text_reviewed": False,
    }


def _retry_wait(error: ValueError, retry: int) -> float | None:
    if getattr(error, "code", None) != HTTP_TOO_MANY_REQUESTS or retry >= len(RETRY_BACKOFF_SECONDS):
        return None
    server_wait = getattr(error, "retry_after", None)
    wait = RETRY_BACKOFF_SECONDS[retry] if server_wait is None else server_wait
    return min(wait, RETRY_AFTER_MAX_SECONDS)


def _fetch(url: str, sleep: Callable[[float], None]) -> dict:
    retry = 0
    while True:
        try:
            return request_json(url)
        except ValueError as error:
            wait = _retry_wait(error, retry)
            if wait is None:
                raise
            sleep(wait)
            retry += 1


def search_literature(
    queries: list[str], *, offline: bool = False, sleep: Callable[[float], None] = time.sleep
) -> dict:
    queries = list(dict.fromkeys(q.strip() for q in queries if q.strip()))
    if len(queries) > MAX_QUERIES or any(len(q) > MAX_QUERY_CHARS for q in queries):
        raise ValueError(f"Use at most {MAX_QUERIES} literature queries, each <= {MAX_QUERY_CHARS} characters")
    if offline or not queries:
        errors = [] if offline else ["No --web-query given; literature not searched"]
        return {"status": "not_searched", "queries": queries, "items": [], "errors": errors}
    items, errors = {}, []
    for position, query in enumerate(queries):
        if position:
            sleep(QUERY_SPACING_SECONDS)
        try:
            url = ENDPOINT + "?" + urlencode({"query.bibliographic": query, "rows": ROWS_PER_QUERY})
            records = _fetch(url, sleep).get("message", {}).get("items")
            if not isinstance(records, list):
                raise ValueError("Crossref returned invalid records")
            for record in records:
                paper = _paper(record)
                items[paper["id"]] = paper
        except (ValueError, TypeError, AttributeError) as exc:
            code = getattr(exc, "code", None)
            suffix = f" (HTTP 429 after {len(RETRY_BACKOFF_SECONDS)} retries)" if code == HTTP_TOO_MANY_REQUESTS else ""
            errors.append(f"Crossref search failed for query: {query}{suffix}")
    return {
        "status": "error" if errors else "discovered",
        "provider": "Crossref",
        "searched_at": now(),
        "queries": queries,
        "items": list(items.values()),
        "errors": errors,
        "scope": "DOI metadata only; open primary sources before citing",
    }
