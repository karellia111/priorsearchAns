"""Check handoff claims against their quoted sources, locally. Reading order, not a verdict.

The tool only does what a machine does reliably: every figure in a claim must appear among the
numbers of its quoted source. Whether the source supports the claim's meaning is for the reader
(human or agent) to judge by reading it.

Routes:
  figure_missing - a figure in the claim is not in the source: re-read first.
  read           - the claim has no figures: read the source.
  figures_found  - every figure appears in the source; meaning unchecked, lower priority.

A figure is a number with a decimal point, or a number followed by a unit: %, bp, x, or the
Korean units 배 ("times"), 원 (won) and 달러 (dollars). Bare integers (IDs, years, section
numbers) are not figures: on 2,446 real handoff claims, counting them flagged 41%, against 5% for
this rule.
"""

import re

MAX_CLAIMS = 500  # accident guards only
MAX_CLAIM_CHARS = 1_000
MAX_CLAIM_SOURCE_CHARS = 20_000
ROUTES = ("figure_missing", "read", "figures_found")
_DASHES = str.maketrans({"−": "-", "–": "-"})
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
FIGURE = re.compile(
    r"(?<![\w.])-?\d+(?:\.\d+)?(?=\s*(?:%|bp|bps|x\b|배|원|달러))"  # number with a unit
    r"|(?<![\w.§-])-?\d+\.\d+(?!\w|\.\d)"  # decimal number; a sentence period may follow
)
NUMBER = re.compile(r"\d+(?:\.\d+)?")


def _normalize(text: str) -> str:
    return _THOUSANDS.sub("", text.translate(_DASHES))


def figures(text: str) -> frozenset[str]:
    """Figures in a claim, sign dropped (sources often state the sign in words)."""
    return frozenset(match.lstrip("-") for match in FIGURE.findall(_normalize(text)))


def numbers(text: str) -> frozenset[str]:
    return frozenset(NUMBER.findall(_normalize(text)))


def _text(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Each claim needs a non-empty string {name}")
    return value.strip()


def validate_claims(claims: object) -> list[dict]:
    if not isinstance(claims, list) or not claims:
        raise ValueError("Supply a non-empty list of claims")
    if len(claims) > MAX_CLAIMS:
        raise ValueError(f"At most {MAX_CLAIMS} claims per run")
    normalized = []
    for row in claims:
        if not isinstance(row, dict):
            raise ValueError("Each claim must be an object")
        claim = _text(row.get("claim"), "claim")
        if len(claim) > MAX_CLAIM_CHARS:
            raise ValueError(f"Claims must be at most {MAX_CLAIM_CHARS} characters")
        normalized.append(
            {
                "claim": claim,
                "source_id": _text(row.get("source_id"), "source_id"),
                "source_text": _text(row.get("source_text"), "source_text")[:MAX_CLAIM_SOURCE_CHARS],
            }
        )
    return normalized


def route(claim: str, source_text: str) -> dict:
    wanted = figures(claim)
    missing = wanted - numbers(source_text)
    if not wanted:
        decided = "read"
    elif missing:
        decided = "figure_missing"
    else:
        decided = "figures_found"
    return {"route": decided, "figures": sorted(wanted), "missing": sorted(missing)}


def check_claims(claims: object) -> dict:
    rows = validate_claims(claims)
    items = [
        {"source_id": row["source_id"], "claim": row["claim"], **route(row["claim"], row["source_text"])}
        for row in rows
    ]
    return {
        "status": "checked",
        "method": "local_figure_match",
        "claims_submitted": len(rows),
        "summary": {name: sum(item["route"] == name for item in items) for name in ROUTES},
        "items": items,
        "errors": [],
    }
