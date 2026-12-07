"""`check`: one review packet per proposal. Reading order, not a verdict.

Queries (the hypothesis plus each --query) go to the resident service when it answers, otherwise
to an in-process searcher. Topics and files from every query are merged by best score and
interleaved (topic 1, file 1, topic 2, ...) into candidates that `finish` can hash-check.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Sequence
from itertools import zip_longest
from pathlib import Path

from priorsearch.search import TOP_FILES, TOP_KEYWORD, TOP_TOPICS
from priorsearch.settings import Settings
from priorsearch.workflow.literature import search_literature
from priorsearch.workflow.records import file_hash, local_file, registry_summary, validate_proposal
from priorsearch.workflow.report import render_report, review_template
from priorsearch.workflow.storage import digest, now, write_json

MAX_QUERIES = 4
READ_FIRST = 5
MAX_CANDIDATES = 24
TOPIC_EXCERPT_CHARS = 600
SERVICE_TIMEOUT_SECONDS = 30

Search = Callable[[str], dict]


def service_search(settings: Settings) -> Search | None:
    """A search function backed by the resident HTTP service, or None if it does not answer or serves
    another repository (two repos can share a port; their indexes must never mix)."""
    base = f"http://{settings.host}:{settings.port}"
    try:
        with urllib.request.urlopen(base + "/health", timeout=2) as response:  # noqa: S310 (localhost)
            health = json.loads(response.read())
    except (urllib.error.URLError, OSError, ValueError):
        return None
    if not isinstance(health, dict) or health.get("root") != str(settings.root):
        return None

    def search(query: str) -> dict:
        params = urllib.parse.urlencode(
            {"q": query, "k_topics": TOP_TOPICS, "k_files": TOP_FILES, "k_keyword": TOP_KEYWORD}
        )
        with urllib.request.urlopen(f"{base}/search?{params}", timeout=SERVICE_TIMEOUT_SECONDS) as response:  # noqa: S310
            return json.loads(response.read())

    return search


def local_search(settings: Settings) -> Search:
    from priorsearch.embed import load_encoder
    from priorsearch.search import Searcher

    searcher = Searcher(settings, load_encoder(settings))
    if not searcher.stats()["chunks"]:
        raise RuntimeError("the index is empty: run `priorsearch index` first")
    return searcher.search


def packet_queries(proposal: dict, extra: Sequence[str]) -> list[str]:
    queries = list(dict.fromkeys(q.strip() for q in [proposal["hypothesis"], *extra] if q.strip()))
    if len(queries) > MAX_QUERIES:
        raise ValueError(f"Use at most {MAX_QUERIES} queries per packet, the hypothesis included")
    return queries


def _merge(results: Sequence[dict], name: str, key: str, limit: int) -> list[dict]:
    best: dict[str, dict] = {}
    for result in results:
        for item in result.get(name, []):
            if item[key] not in best or item["score"] > best[item[key]]["score"]:
                best[item[key]] = item
    return sorted(best.values(), key=lambda item: -item["score"])[:limit]


def merge_results(results: Sequence[dict]) -> dict:
    return {
        "topics": _merge(results, "topics", "topic", TOP_TOPICS),
        "files": _merge(results, "files", "path", TOP_FILES),
        "keyword": _merge(results, "keyword", "path", TOP_KEYWORD),
    }


def topic_document(settings: Settings, dirs: Sequence[str]) -> str | None:
    """The folder's main record: a configured note name first, then any .md, then any .py."""
    for directory in dirs:
        folder = settings.root / directory
        if not folder.is_dir():
            continue
        for name in settings.topic_notes:
            if (folder / name).is_file():
                return f"{directory}/{name}"
        for pattern in ("*.md", "*.py"):
            found = sorted(p for p in folder.glob(pattern) if p.is_file())
            if found:
                return found[0].relative_to(settings.root).as_posix()
    return None


def _topic_candidate(settings: Settings, topic: dict) -> dict:
    dirs = topic.get("dirs") or []
    relative = topic_document(settings, dirs)
    if relative is None:
        raise ValueError(f"no document in {', '.join(dirs) or '(no folder)'}")
    path = local_file(settings, relative)
    text = path.read_text(encoding="utf-8", errors="replace")
    return {
        "id": f"topic:{topic['topic']}",
        "path": relative,
        "start_line": 1,
        "end_line": max(1, text.count("\n") + (not text.endswith("\n"))),
        "kind": "topic",
        "text": f"Topic {topic['topic']} — folders: {', '.join(dirs)}\n\n{text[:TOPIC_EXCERPT_CHARS]}",
        "sha256": file_hash(path),
        "score": float(topic["score"]),
        "source": "topic",
    }


def _file_candidate(settings: Settings, hit: dict) -> dict:
    start, end = (int(v) for v in hit.get("lines") or [1, 1])
    path = local_file(settings, hit["path"])
    return {
        "id": f"file:{hit['path']}#L{start}-{end}",
        "path": hit["path"],
        "start_line": start,
        "end_line": end,
        "kind": str(hit.get("kind", "")),
        "text": str(hit.get("excerpt", "")),
        "sha256": file_hash(path),
        "score": float(hit["score"]),
        "source": "file",
    }


def candidates(settings: Settings, merged: dict) -> tuple[list[dict], list[str]]:
    """(candidates in reading order, skipped reasons). One per path; first occurrence wins."""
    order = [
        (kind, item)
        for pair in zip_longest(merged["topics"], merged["files"])
        for kind, item in zip(("topic", "file"), pair, strict=True)
        if item is not None
    ]
    out, skipped, seen = [], [], set()
    for kind, item in order:
        try:
            candidate = _topic_candidate(settings, item) if kind == "topic" else _file_candidate(settings, item)
        except (ValueError, OSError, KeyError, TypeError) as exc:
            skipped.append(f"{kind} {item.get('topic') or item.get('path')}: {exc}")
            continue
        if candidate["path"] not in seen:
            seen.add(candidate["path"])
            out.append(candidate)
    ranked = [
        {**c, "rank": rank, "read_first": rank <= READ_FIRST} for rank, c in enumerate(out[:MAX_CANDIDATES], start=1)
    ]
    return ranked, skipped


def make_packet(
    settings: Settings,
    proposal: dict,
    queries: Sequence[str] = (),
    web_queries: Sequence[str] = (),
    *,
    offline: bool = False,
    search: Search | None = None,
) -> Path:
    proposal = validate_proposal(proposal)
    all_queries = packet_queries(proposal, queries)
    run = search or service_search(settings) or local_search(settings)
    merged = merge_results([run(q) for q in all_queries])
    internal, skipped = candidates(settings, merged)
    report = {
        "schema_version": 1,
        "created_at": now(),
        "status": "pending_review",
        "proposal": proposal,
        "proposal_hash": digest(proposal),
        "queries": all_queries,
        "search": {**merged, "skipped": skipped},
        "internal": internal,
        "registry": registry_summary(settings),
        "literature": search_literature(list(web_queries), offline=offline),
    }
    folder = settings.state_dir / "reports" / (proposal["id"] + "-" + digest(report)[:12])
    write_json(folder / "report.json", report)
    write_json(folder / "review.json", review_template(report))
    (folder / "report.md").write_text(render_report(report), encoding="utf-8")
    return folder
