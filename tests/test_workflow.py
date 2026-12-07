"""Review packets, the registry and claims."""

from __future__ import annotations

import json

import pytest

from priorsearch import store
from priorsearch.embed import hash_encode
from priorsearch.search import Searcher
from priorsearch.workflow import claims, packet, records
from priorsearch.workflow.storage import digest, read_json


def _proposal(**extra) -> dict:
    base = {field: "" for field in records.PROPOSAL_FIELDS}
    return {
        **base,
        "id": "soil-retry",
        "hypothesis": "Soil moisture sensors drift after rain and need recalibration",
        **extra,
    }


def _packet(settings) -> tuple[dict, dict]:
    store.update(settings, hash_encode)
    searcher = Searcher(settings, hash_encode)
    folder = packet.make_packet(
        settings, _proposal(), ["capacitive sensor calibration"], offline=True, search=searcher.search
    )
    return read_json(folder / "report.json"), read_json(folder / "review.json")


def test_packet_reading_order(settings) -> None:
    report, review = _packet(settings)
    internal = report["internal"]
    assert [c["rank"] for c in internal] == list(range(1, len(internal) + 1))
    assert sum(c["read_first"] for c in internal) == min(packet.READ_FIRST, len(internal))
    assert internal[0]["source"] == "topic" and internal[0]["id"] == "topic:soil_moisture"
    assert internal[0]["path"] == "research/soil_moisture/NOTES.md"
    assert len({c["path"] for c in internal}) == len(internal)
    assert [c["id"] for c in review["internal_checks"]] == [c["id"] for c in internal]
    assert report["queries"][0].startswith("Soil moisture") and report["literature"]["status"] == "not_searched"


def test_too_many_queries(settings) -> None:
    with pytest.raises(ValueError, match="at most"):
        packet.packet_queries(_proposal(), ["a", "b", "c", "d"])


def _filled(report: dict, review: dict) -> dict:
    return {
        **review,
        "reviewer": "agent",
        "decision": "followup",
        "rationale": "Earlier work used a different entry rule.",
        "difference_from_prior_work": "New exit rule.",
        "internal_checks": [{"id": c["id"], "finding": "read"} for c in report["internal"]],
        "web_queries": ["soil moisture sensor drift"],
        "web_searched_at": "2026-12-08",
        "web_search_scope": "Crossref only",
        "external_checks": [],
        "no_sources_explanation": "No paper tests this exit.",
    }


def test_finish_then_record(settings) -> None:
    report = _packet(settings)[0]
    complete = {**_proposal(), **{f: "x" for f in records.PROPOSAL_FIELDS if f not in ("id", "hypothesis")}}
    report = {**report, "proposal": complete, "proposal_hash": digest(complete)}
    review = _filled(report, {"proposal_hash": report["proposal_hash"]})
    first = records.finish_review(settings, report, review)
    assert first.parent == settings.root / "experiments" / "soil-retry"
    (settings.root / "results.csv").write_text("metric,value\n", encoding="utf-8")
    second = records.register_outcome(
        settings, first, {"progress": "completed", "conclusion": "done", "execution_evidence": ["results.csv"]}
    )
    assert read_json(second)["previous_revision"] == digest(read_json(first))
    assert [r["progress"] for r in records.registry_summary(settings)] == ["completed"]
    with pytest.raises(ValueError, match="Code alone"):
        records.register_outcome(
            settings, first, {"progress": "completed", "conclusion": "x", "execution_evidence": ["baseline/run.py"]}
        )


def test_stale_and_incomplete_reviews_are_rejected(settings) -> None:
    report, review = _packet(settings)
    complete = {**_proposal(), **{f: "x" for f in records.PROPOSAL_FIELDS if f not in ("id", "hypothesis")}}
    report = {**report, "proposal": complete, "proposal_hash": digest(complete)}
    review = _filled(report, {"proposal_hash": report["proposal_hash"]})
    with pytest.raises(ValueError, match="every internal candidate"):
        records.validate_review(settings, report, {**review, "internal_checks": review["internal_checks"][1:]})
    (settings.root / report["internal"][0]["path"]).write_text("changed\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Stale"):
        records.validate_review(settings, report, review)


@pytest.mark.parametrize("bad", ["/etc/passwd", "../x.md", ".env", "research/reaction_time_holdout/data.md"])
def test_local_file_guards(settings, bad: str) -> None:
    with pytest.raises(ValueError):
        records.local_file(settings, bad)


@pytest.mark.parametrize(
    ("claim", "route"),
    [
        ("Sharpe was 1.30.", "figures_found"),
        ("Sharpe was 1.35.", "figure_missing"),
        ("Spread was 12bp.", "figures_found"),
        ("Covers US stocks.", "read"),
    ],
)
def test_claim_routes(claim: str, route: str) -> None:
    assert claims.route(claim, "Sharpe 1.30, spread 12 bp, return 2.04%.")["route"] == route


def test_claims_ignore_ids_and_normalize() -> None:
    assert claims.figures("LIT-1483 in §3.2 of the 2026 draft, table 12") == frozenset()
    assert claims.figures("fell to −3.62") == {"3.62"}
    assert claims.route("cost 1,234.5원", "cost 1234.5")["route"] == "figures_found"
    result = claims.check_claims([{"claim": "x 1.1", "source_id": "s", "source_text": "1.1"}])
    assert json.dumps(result["summary"]) == '{"figure_missing": 0, "read": 0, "figures_found": 1}'


def test_service_for_another_repository_is_not_used(settings) -> None:
    """Two repos can share a port: a service whose root differs must never answer for this one."""
    import http.server
    import threading

    roots = {"value": "/some/other/repo"}

    class Health(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802 (stdlib name)
            body = json.dumps({"status": "ok", "root": roots["value"]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args) -> None:
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Health)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        local = settings.__class__(**{**settings.__dict__, "port": server.server_address[1]})
        assert packet.service_search(local) is None
        roots["value"] = str(settings.root)
        assert packet.service_search(local) is not None
    finally:
        server.shutdown()
