"""priorsearch CLI. Run from the repository you want to search, or pass --root."""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from importlib import resources
from pathlib import Path

from priorsearch import settings as settings_mod
from priorsearch.search import TOP_FILES, TOP_KEYWORD, TOP_TOPICS


def _print_result(result: dict) -> None:
    print(f"# {result['note']}\n\n## topics")
    for t in result["topics"]:
        print(f"  {t['score']:.3f}  {t['topic']}  ({', '.join(t['dirs'])})")
    for name in ("files", "keyword"):
        print(f"\n## {name}")
        for f in result[name]:
            print(f"  {f['score']:.3f}  {f['path']}:{f['lines'][0]}-{f['lines'][1]}  [{f['kind']}]")
            print(f"         {f['excerpt'][:200]}")


def cmd_init(args, s: settings_mod.Settings) -> int:
    target = s.root / settings_mod.SETTINGS_FILE
    if target.exists():
        print(f"{target} already exists; not overwritten", file=sys.stderr)
        return 1
    target.write_text(resources.files("priorsearch").joinpath("example.toml").read_text(encoding="utf-8"))
    print(f"wrote {target}. Add `{settings_mod.STATE_DIR}/` to .gitignore, then run `priorsearch index`.")
    return 0


def cmd_index(args, s: settings_mod.Settings) -> int:
    from priorsearch import store
    from priorsearch.embed import load_encoder

    stats = store.update(s, load_encoder(s))
    print(json.dumps({k: v for k, v in stats.items() if k != "errors"}, ensure_ascii=False))
    for error in stats["errors"][:20]:
        print("  error:", error, file=sys.stderr)
    return 0


def cmd_search(args, s: settings_mod.Settings) -> int:
    from priorsearch.workflow.packet import service_search

    remote = service_search(s)
    if remote is not None and (args.topics, args.files, args.keyword) == (TOP_TOPICS, TOP_FILES, TOP_KEYWORD):
        result = remote(args.query)
    else:
        from priorsearch.embed import load_encoder
        from priorsearch.search import Searcher

        result = Searcher(s, load_encoder(s)).search(args.query, args.topics, args.files, args.keyword)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=1))
    else:
        _print_result(result)
    return 0


def cmd_serve(args, s: settings_mod.Settings) -> int:
    from priorsearch.server import serve

    serve(s, "stdio" if args.stdio else "http")
    return 0


def cmd_bench(args, s: settings_mod.Settings) -> int:
    from priorsearch import bench
    from priorsearch.embed import load_encoder
    from priorsearch.search import Searcher

    print(json.dumps(bench.run(Searcher(s, load_encoder(s)), bench.load_labels(args.labels)), indent=1))
    return 0


def cmd_new(args, s: settings_mod.Settings) -> int:
    from priorsearch.workflow.records import PROPOSAL_FIELDS, validate_proposal
    from priorsearch.workflow.storage import identifier, write_json

    proposal = {field: "" for field in PROPOSAL_FIELDS}
    proposal.update(id=identifier(args.id), hypothesis=args.hypothesis)
    write_json(args.output, validate_proposal(proposal))
    print(json.dumps({"proposal": str(args.output)}))
    return 0


def cmd_check(args, s: settings_mod.Settings) -> int:
    from priorsearch.workflow.packet import make_packet
    from priorsearch.workflow.storage import read_json

    folder = make_packet(s, read_json(args.proposal), args.query, args.web_query, offline=args.offline)
    print(json.dumps({"report_directory": str(folder), "status": "pending_review"}))
    return 0


def cmd_finish(args, s: settings_mod.Settings) -> int:
    from priorsearch.workflow.records import finish_review
    from priorsearch.workflow.storage import read_json

    print(json.dumps({"record": str(finish_review(s, read_json(args.report), read_json(args.review)))}))
    return 0


def cmd_record(args, s: settings_mod.Settings) -> int:
    from priorsearch.workflow.records import register_outcome
    from priorsearch.workflow.storage import read_json

    print(json.dumps({"record": str(register_outcome(s, args.previous, read_json(args.outcome)))}))
    return 0


def cmd_list(args, s: settings_mod.Settings) -> int:
    from priorsearch.workflow.records import registry_summary

    print(json.dumps(registry_summary(s), ensure_ascii=False, indent=1))
    return 0


def cmd_claims(args, s: settings_mod.Settings) -> int:
    from priorsearch.workflow.claims import check_claims
    from priorsearch.workflow.storage import read_json, write_json

    if args.output.exists():
        raise ValueError("--output already exists; claim results are never overwritten")
    result = check_claims(read_json(args.input).get("claims"))
    write_json(args.output, result)
    print(json.dumps({"claims_result": str(args.output), "summary": result["summary"]}))
    return 0


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(prog="priorsearch", description=__doc__)
    cli.add_argument(
        "--root",
        type=Path,
        default=None,
        help="repository to search (default: cwd; for serve, $CLAUDE_PROJECT_DIR when Claude Code sets it)",
    )
    sub = cli.add_subparsers(dest="command", required=True)
    sub.add_parser("init", help="write a starter priorsearch.toml").set_defaults(func=cmd_init)
    sub.add_parser("index", help="index changed files (first run downloads the model)").set_defaults(func=cmd_index)
    s = sub.add_parser("search", help="topics + files + keyword hits for a hypothesis")
    s.add_argument("query")
    s.add_argument("--topics", type=int, default=TOP_TOPICS)
    s.add_argument("--files", type=int, default=TOP_FILES)
    s.add_argument("--keyword", type=int, default=TOP_KEYWORD)
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_search)
    v = sub.add_parser("serve", help="MCP server: HTTP service (default) or --stdio for a client to spawn")
    v.add_argument("--stdio", action="store_true")
    v.set_defaults(func=cmd_serve)
    b = sub.add_parser("bench", help="recall on your own labels (JSONL)")
    b.add_argument("labels", type=Path)
    b.set_defaults(func=cmd_bench)
    n = sub.add_parser("new", help="write a proposal template")
    n.add_argument("id")
    n.add_argument("--hypothesis", required=True)
    n.add_argument("--output", type=Path, required=True)
    n.set_defaults(func=cmd_new)
    c = sub.add_parser("check", help="review packet: search results in reading order, registry, Crossref")
    c.add_argument("--proposal", type=Path, required=True)
    c.add_argument("--query", action="append", default=[])
    c.add_argument("--web-query", action="append", default=[])
    c.add_argument("--offline", action="store_true", help="no network (Crossref off)")
    c.set_defaults(func=cmd_check)
    f = sub.add_parser("finish", help="validate a filled review.json and register it")
    f.add_argument("--report", type=Path, required=True)
    f.add_argument("--review", type=Path, required=True)
    f.set_defaults(func=cmd_finish)
    r = sub.add_parser("record", help="append a run outcome as a new registry revision")
    r.add_argument("--previous", type=Path, required=True)
    r.add_argument("--outcome", type=Path, required=True)
    r.set_defaults(func=cmd_record)
    sub.add_parser("list", help="latest revision of each registered experiment").set_defaults(func=cmd_list)
    k = sub.add_parser("claims", help="check claim figures against their quoted sources (local)")
    k.add_argument("--input", type=Path, required=True)
    k.add_argument("--output", type=Path, required=True)
    k.set_defaults(func=cmd_claims)
    return cli


def default_root(command: str) -> Path:
    """Claude Code may start a plugin's server in the plugin folder, and passes the project in CLAUDE_PROJECT_DIR."""
    project = os.environ.get("CLAUDE_PROJECT_DIR")
    if command == "serve" and project:
        return Path(project)
    return Path.cwd()


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    args = parser().parse_args(argv)
    try:
        return args.func(args, settings_mod.load(args.root or default_root(args.command)))
    except (ValueError, OSError, RuntimeError, KeyError, sqlite3.Error) as error:
        print(f"priorsearch: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
