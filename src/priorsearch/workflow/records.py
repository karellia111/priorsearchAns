"""Proposals, evidence reviews and the append-only experiment registry.

A review is the agent's attestation that it read the candidates, not a scientific verdict.
Registry records are never edited: an outcome is a new revision pointing at the previous one.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from urllib.parse import urlsplit

from priorsearch.settings import Settings
from priorsearch.workflow.storage import digest, identifier, now, read_json, write_json

PROPOSAL_FIELDS = ("id", "hypothesis", "universe", "sample", "signal", "horizon", "benchmark", "costs", "data_version")
DECISIONS = ("reuse", "followup", "new_experiment", "defer")
PROGRESS = ("implemented", "running", "completed", "abandoned")
FIELD_CHARS = 3_000
CODE_SUFFIXES = (".py", ".ipynb", ".r", ".jl", ".m", ".js", ".ts")


def validate_proposal(proposal: dict, *, complete: bool = False) -> dict:
    identifier(proposal.get("id"))
    for field in PROPOSAL_FIELDS:
        value = proposal.get(field, "")
        if not isinstance(value, str) or len(value) > FIELD_CHARS:
            raise ValueError(f"{field} must be a string of at most {FIELD_CHARS} characters")
        if (complete or field == "hypothesis") and not value.strip():
            raise ValueError(f"Missing proposal field: {field}")
    return {field: proposal.get(field, "").strip() for field in PROPOSAL_FIELDS}


def local_file(settings: Settings, value: object) -> Path:
    """A repository file the review may cite: relative, visible, not excluded, no symlinks."""
    if not isinstance(value, str) or not value or Path(value).is_absolute():
        raise ValueError("Evidence paths must be repository-relative")
    parts = Path(value).parts
    if ".." in parts:
        raise ValueError("Invalid evidence path")
    if any(part.startswith(".") for part in parts):
        raise ValueError("Hidden files cannot be used as evidence")
    is_registry_json = parts[0] == settings.registry_dir and value.endswith(".json")
    if settings.excluded(value) and not is_registry_json:
        raise ValueError(f"Excluded path (see [index] exclude): {value}")
    path = settings.root
    for part in parts:  # only links inside the repository matter
        path = path / part
        if path.is_symlink():
            raise ValueError("Symlink evidence is not supported")
    if not path.resolve().is_relative_to(settings.root.resolve()) or not path.is_file():
        raise ValueError(f"Evidence file not found inside repository: {value}")
    return path


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _text(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Review requires {name}")
    return value.strip()


def _url(value: object) -> str:
    value = _text(value, "source URL")
    parts = urlsplit(value)
    if parts.scheme not in {"http", "https"} or not parts.hostname or parts.username:
        raise ValueError("Source URL must be public HTTP(S)")
    return value


def _is_code(path: str) -> bool:
    return path.lower().endswith(CODE_SUFFIXES)


def validate_review(settings: Settings, report: dict, review: dict) -> dict:
    if digest(report["proposal"]) != report.get("proposal_hash"):
        raise ValueError("Report proposal hash is invalid")
    decision = review.get("decision")
    if decision not in DECISIONS:
        raise ValueError(f"decision must be one of {', '.join(DECISIONS)}")
    if review.get("proposal_hash") != report["proposal_hash"]:
        raise ValueError("Review does not match the proposal hash")
    for name in ("rationale", "difference_from_prior_work", "reviewer"):
        _text(review.get(name), name)
    if decision == "defer":
        return {**review, "status": "deferred", "reviewed_at": now()}
    validate_proposal(report["proposal"], complete=True)
    _validate_local_review(settings, report, review)
    _validate_web_review(review)
    return {**review, "status": "reviewed", "reviewed_at": now()}


def _validate_local_review(settings: Settings, report: dict, review: dict) -> None:
    """Every candidate needs an explicit finding, low-ranked ones included, against unchanged files."""
    candidates = {item["id"]: item for item in report["internal"]}
    checks = review.get("internal_checks", [])
    if not isinstance(checks, list) or {c.get("id") for c in checks if isinstance(c, dict)} != set(candidates):
        raise ValueError("Review every internal candidate (internal_checks ids must match the packet)")
    if not checks:
        _text(review.get("internal_search_limitations"), "internal_search_limitations")
    for check in checks:
        candidate = candidates[check["id"]]
        _text(check.get("finding"), "internal finding")
        if file_hash(local_file(settings, candidate["path"])) != candidate["sha256"]:
            raise ValueError(f"Stale evidence: {candidate['path']} changed; run check again")
    if review["decision"] == "reuse":
        evidence = review.get("execution_evidence", [])
        if not isinstance(evidence, list) or not evidence:
            raise ValueError("Reuse requires completed-run evidence (results or logs), not just code")
        for value in evidence:
            local_file(settings, value)
        if all(_is_code(value) for value in evidence):
            raise ValueError("Code alone cannot establish a completed run")


def _validate_web_review(review: dict) -> None:
    queries = review.get("web_queries")
    if not isinstance(queries, list) or not queries or not all(isinstance(q, str) and q.strip() for q in queries):
        raise ValueError("Record the actual web queries, including synonym searches")
    _text(review.get("web_searched_at"), "web_searched_at")
    _text(review.get("web_search_scope"), "web_search_scope")
    sources = review.get("external_checks")
    if not isinstance(sources, list):
        raise ValueError("external_checks must be a list")
    for source in sources:
        _url(source.get("url"))
        if source.get("access") not in {"full_text", "abstract", "publisher_page"}:
            raise ValueError(
                "Record actual source access (full_text, abstract, publisher_page); snippets are not evidence"
            )
        _text(source.get("finding"), "external finding")
        _text(source.get("relation"), "external relation to proposal")
    if not sources:
        _text(review.get("no_sources_explanation"), "no_sources_explanation")


def _registry(settings: Settings) -> Path:
    return settings.root / settings.registry_dir


def finish_review(settings: Settings, report: dict, review: dict) -> Path:
    validated = validate_review(settings, report, review)
    record = {
        "schema_version": 1,
        "proposal": report["proposal"],
        "proposal_hash": report["proposal_hash"],
        "review": validated,
        "progress": "not_run",
        "conclusion": "not_assessed",
        "execution_evidence": [],
        "created_at": now(),
        "packet_digest": digest(report),
        "search_queries": report.get("queries", []),
        "internal_sources": [
            {key: source[key] for key in ("id", "path", "start_line", "end_line", "sha256")}
            for source in report["internal"]
        ],
    }
    path = _registry(settings) / report["proposal"]["id"] / (digest(record)[:20] + ".json")
    write_json(path, record)
    return path


def register_outcome(settings: Settings, previous: Path, outcome: dict) -> Path:
    record = read_json(previous)
    experiment_id = identifier(record["proposal"]["id"])
    if record["review"]["status"] != "reviewed":
        raise ValueError("Complete the evidence review (finish) before recording a run")
    progress = outcome.get("progress")
    if progress not in PROGRESS:
        raise ValueError(f"progress must be one of {', '.join(PROGRESS)}")
    conclusion = _text(outcome.get("conclusion"), "conclusion")
    paths = outcome.get("execution_evidence", [])
    if not isinstance(paths, list) or (progress == "completed" and not paths):
        raise ValueError("Completed experiments require result or log evidence")
    if progress == "completed" and all(_is_code(p) for p in paths):
        raise ValueError("Code alone cannot establish a completed run")
    sources = [{"path": value, "sha256": file_hash(local_file(settings, value))} for value in paths]
    revised = {
        **record,
        "progress": progress,
        "conclusion": conclusion,
        "execution_evidence": sources,
        "created_at": now(),
        "previous_revision": digest(record),
    }
    path = _registry(settings) / experiment_id / (digest(revised)[:20] + ".json")
    write_json(path, revised)
    return path


def _latest(settings: Settings) -> list[tuple[Path, dict]]:
    pairs = [(p, read_json(p)) for p in sorted(_registry(settings).glob("*/*.json"))]
    latest: dict[str, tuple[Path, dict]] = {}
    for path, record in sorted(pairs, key=lambda pair: pair[1].get("created_at", "")):
        if isinstance(record.get("proposal"), dict) and "id" in record["proposal"]:
            latest[record["proposal"]["id"]] = (path, record)
    return list(latest.values())


def registry_records(settings: Settings) -> list[dict]:
    return [record for _, record in _latest(settings)]


def registry_summary(settings: Settings) -> list[dict]:
    base = _registry(settings)
    return [
        {
            "id": record["proposal"]["id"],
            "progress": record.get("progress", "unknown"),
            "conclusion": record.get("conclusion", ""),
            "record": path.relative_to(base).as_posix(),
        }
        for path, record in _latest(settings)
    ]
