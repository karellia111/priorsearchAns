"""Recall benchmark on your own labels: does the search surface work you already know overlaps?

Labels file, one JSON object per line:
    {"query": "hypothesis text", "targets": ["topic_or_folder_name", ...], "exclude": ["path/prefix/", ...]}
A topic hit = a returned topic whose name is a target. A file hit = a returned path with a target as one
of its folders, or a file stem equal to a target or starting with "<target>_". `exclude` drops paths that
would leak the answer (for example the note the label was written from).
"""

from __future__ import annotations

import json
from pathlib import Path, PurePosixPath

from priorsearch.search import MAX_QUERY_CHARS, Searcher

KS = (1, 3, 5, 10, 20)


def load_labels(path: Path) -> list[dict]:
    cases = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        query, targets = row.get("query"), row.get("targets")
        if not isinstance(query, str) or not query.strip():
            raise ValueError(f"{path}:{number}: query must be a non-empty string")
        if not isinstance(targets, list) or not targets or not all(isinstance(t, str) for t in targets):
            raise ValueError(f"{path}:{number}: targets must be a non-empty list of strings")
        exclude = row.get("exclude", [])
        if not isinstance(exclude, list) or not all(isinstance(e, str) for e in exclude):
            raise ValueError(f"{path}:{number}: exclude must be a list of path prefixes")
        cases.append({"query": query, "targets": targets, "exclude": exclude})
    if not cases:
        raise ValueError(f"{path}: no labels")
    return cases


def path_hits(path: str, targets: list[str]) -> bool:
    pure = PurePosixPath(path)
    folders = {p.replace("-", "_").casefold() for p in pure.parts[:-1]}
    stem = pure.stem.casefold()
    wanted = [t.replace("-", "_").casefold() for t in targets]
    return any(t in folders or stem == t or stem.startswith(t + "_") for t in wanted)


def _first(flags: list[bool]) -> int | None:
    return next((i + 1 for i, flag in enumerate(flags) if flag), None)


def _rate(firsts: list[int | None], k: int) -> float:
    return round(sum(1 for f in firsts if f is not None and f <= k) / len(firsts), 3)


def run(searcher: Searcher, cases: list[dict]) -> dict:
    k_max = max(KS)
    firsts: dict[str, list] = {"topics": [], "files": [], "keyword": []}
    union = 0
    for case in cases:
        prefixes = tuple(case["exclude"])

        def exclude(path: str, text: str, prefixes: tuple[str, ...] = prefixes) -> bool:
            return bool(prefixes) and path.startswith(prefixes)

        result = searcher.search(case["query"][:MAX_QUERY_CHARS], k_max, k_max, k_max, exclude)
        targets = {t.casefold() for t in case["targets"]}
        topic_first = _first([t["topic"].casefold() in targets for t in result["topics"]])
        file_first = _first([path_hits(f["path"], case["targets"]) for f in result["files"]])
        firsts["topics"].append(topic_first)
        firsts["files"].append(file_first)
        firsts["keyword"].append(_first([path_hits(f["path"], case["targets"]) for f in result["keyword"]]))
        union += any(f is not None and f <= 10 for f in (topic_first, file_first))
    summary = {name: {f"R@{k}": _rate(values, k) for k in KS} for name, values in firsts.items()}
    summary["topics10_or_files10"] = round(union / len(cases), 3)
    return {"cases": len(cases), "summary": summary}
