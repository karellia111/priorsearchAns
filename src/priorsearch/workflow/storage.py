"""Bounded JSON transport and local records. No credentials anywhere: the only network call is Crossref."""

from __future__ import annotations

import hashlib
import http.client
import json
import math
import re
from datetime import UTC, datetime
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener

TIMEOUT_SECONDS = 30
MAX_RESPONSE_BYTES = 4_000_000  # external responses
MAX_LOCAL_JSON_BYTES = 64_000_000  # accident guard for records this tool wrote itself
USER_AGENT = "priorsearch/0.1"


def now() -> str:
    return datetime.now(UTC).isoformat()


def digest(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def read_json(path: Path) -> dict:
    if path.stat().st_size > MAX_LOCAL_JSON_BYTES:
        raise ValueError("Local JSON file exceeds the local record size limit")
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    return value


def write_json(path: Path, value: dict) -> None:
    """Exclusive creation: earlier reviews and records are never overwritten."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def identifier(value: object) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,79}", value):
        raise ValueError("ID must be 1-80 lowercase letters, digits, '_' or '-'")
    return value


class ApiHttpError(ValueError):
    """HTTP status failure; callers may retry on code and retry_after."""

    def __init__(self, code: int, retry_after: float | None = None) -> None:
        super().__init__(f"API HTTP {code}")
        self.code = code
        self.retry_after = retry_after


def _retry_after_seconds(headers: object) -> float | None:
    try:
        seconds = float(headers.get("Retry-After"))  # type: ignore[attr-defined]
    except (AttributeError, TypeError, ValueError):
        return None
    return seconds if math.isfinite(seconds) and seconds >= 0 else None


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: PLR0913 (stdlib signature)
        raise ValueError("Unexpected API redirect; request was not forwarded")


def request_json(url: str) -> dict:
    """GET a public JSON API with a size limit and no redirects."""
    request = Request(url, headers={"Accept": "application/json", "User-Agent": USER_AGENT})
    try:
        with build_opener(_NoRedirect()).open(request, timeout=TIMEOUT_SECONDS) as response:
            raw = response.read(MAX_RESPONSE_BYTES + 1)
        if len(raw) > MAX_RESPONSE_BYTES:
            raise ValueError("API response exceeds the external response size limit")
        result = json.loads(raw)
        if not isinstance(result, dict):
            raise ValueError("API returned a non-object response")
        return result
    except HTTPError as exc:
        raise ApiHttpError(exc.code, _retry_after_seconds(exc.headers)) from None
    except (URLError, TimeoutError, OSError, UnicodeError, json.JSONDecodeError, http.client.HTTPException):
        raise ValueError("API network error or invalid JSON") from None
