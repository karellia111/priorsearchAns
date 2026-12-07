"""Review packet rendering: the reading order with excerpts, and an empty review to fill."""

from __future__ import annotations


def review_template(report: dict) -> dict:
    return {
        "proposal_hash": report["proposal_hash"],
        "reviewer": "",
        "decision": "defer",
        "rationale": "",
        "difference_from_prior_work": "",
        "internal_checks": [{"id": row["id"], "finding": ""} for row in report["internal"]],
        "internal_search_limitations": "",
        "web_queries": report["literature"]["queries"],
        "web_searched_at": "",
        "web_search_scope": "",
        "external_checks": [],
        "no_sources_explanation": "",
        "execution_evidence": [],
    }


def _excerpt(item: dict) -> list[str]:
    marker = " — read first" if item.get("read_first") else ""
    return [
        f"### {item['rank']}. {item['path']}:{item['start_line']}{marker}",
        f"Source: {item['source']}; kind {item['kind']}; lines {item['start_line']}-{item['end_line']};"
        f" score {item['score']:.3f}",
        "",
        "````text",
        item["text"],
        "````",
        "",
    ]


def _search_lines(search: dict) -> list[str]:
    lines = ["## Search (reading order, not a verdict)", "", "### Topics", ""]
    lines += [f"- {t['score']:.3f} {t['topic']} ({', '.join(t.get('dirs') or [])})" for t in search["topics"]] or [
        "- (none)"
    ]
    lines += ["", "### Keyword matches (reference; not required in review.json)", ""]
    lines += [f"- {k['score']:.3f} {k['path']}:{k['lines'][0]}" for k in search["keyword"]] or ["- (none)"]
    lines += [f"- skipped {reason}" for reason in search.get("skipped", [])]
    return [*lines, ""]


def render_report(report: dict) -> str:
    lines = [
        f"# Prior-work check: {report['proposal']['id']}",
        "",
        "Status: **pending evidence review**. This packet does not approve or run anything.",
        "No matches does not prove novelty. Code existence does not prove a run happened.",
        "",
        f"Proposal: {report['proposal']['hypothesis']}",
        f"Proposal hash: `{report['proposal_hash']}`",
        f"Queries: {' | '.join(report['queries'])}",
        "",
        *_search_lines(report["search"]),
        "## Internal evidence (reading order; every item needs a finding in review.json)",
        "",
    ]
    for item in report["internal"]:
        lines.extend(_excerpt(item))
    lines.extend(["## Registered experiments", ""])
    lines.extend(f"- {r['id']}: {r['progress']} — {r['conclusion']}" for r in report["registry"])
    lines.extend(["", "## Literature discovery (metadata only, not yet read)", ""])
    lines.extend(f"- {i['title']} — {i['url']} ({i['evidence_level']})" for i in report["literature"]["items"])
    lines.extend(
        [
            "",
            "## Next steps",
            "",
            "Read the read-first items in the original, then the rest; search again with other wording if narrow.",
            "Search the web with synonyms and open primary sources; snippets are not evidence.",
            "Fill review.json (findings, differences, actual access level), then run `priorsearch finish`.",
            "",
            "## Errors",
            "",
        ]
    )
    lines.extend(f"- {error}" for error in report["literature"].get("errors", []))
    return "\n".join(lines) + "\n"
