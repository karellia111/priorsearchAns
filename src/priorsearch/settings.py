"""Per-repository settings, read from `priorsearch.toml` at the repository root.

Everything has a default, so a repository without the file still works: every Markdown and
Python file is indexed and every top-level folder is a topic. See `priorsearch.example.toml`.
"""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

SETTINGS_FILE = "priorsearch.toml"
STATE_DIR = ".priorsearch"  # index and reports, inside the searched repository (add it to .gitignore)


@dataclass(frozen=True)
class Rule:
    glob: str
    kind: str


@dataclass(frozen=True)
class Settings:
    root: Path
    include: tuple[Rule, ...] = (Rule("**/*.md", "doc"), Rule("**/*.py", "code"))
    lines: tuple[Rule, ...] = ()  # JSONL/log files where one line is one record
    exclude: tuple[str, ...] = ("**/*holdout*", "**/*holdout*/**")
    prune_dirs: tuple[str, ...] = ("node_modules", "__pycache__", "site-packages", "venv", "dist", "build")
    max_file_bytes: int = 2_000_000
    topic_roots: tuple[str, ...] = ("*",)
    topic_notes: tuple[str, ...] = ("README.md", "NOTES.md", "FINDINGS.md", "RESULT.md", "PLAN.md", "CLAUDE.md")
    topic_spec_glob: str = ""  # e.g. "docs/{name}_*.md": spec documents appended to a topic
    registry_dir: str = "experiments"
    model: str = "BAAI/bge-m3"
    model_cache: str = ""  # HF_HOME for the model; empty = the Hugging Face default cache
    device: str = "auto"
    host: str = "127.0.0.1"
    port: int = 8790
    reindex_seconds: int = 900
    extra: dict = field(default_factory=dict, compare=False, repr=False)

    @property
    def state_dir(self) -> Path:
        return self.root / STATE_DIR

    @property
    def db_path(self) -> Path:
        return self.state_dir / "index.sqlite3"

    def excluded(self, relative: str) -> bool:
        return any(_compiled(pattern).fullmatch(relative) for pattern in self.exclude)


@lru_cache(maxsize=256)
def _compiled(pattern: str) -> re.Pattern[str]:
    return re.compile(glob_regex(pattern))


def glob_regex(pattern: str) -> str:
    """Translate a POSIX path glob: `**/` any folders (or none), `**` anything, `*` and `?` within one name."""
    out, i = [], 0
    while i < len(pattern):
        if pattern.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif pattern.startswith("**", i):
            out.append(".*")
            i += 2
        elif pattern[i] == "*":
            out.append("[^/]*")
            i += 1
        elif pattern[i] == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(pattern[i]))
            i += 1
    return "".join(out)


def matches(pattern: str, relative: str) -> bool:
    return _compiled(pattern).fullmatch(relative) is not None


def _rules(rows: object, name: str) -> tuple[Rule, ...]:
    if not isinstance(rows, list):
        raise ValueError(f"{SETTINGS_FILE}: {name} must be a list of {{glob, kind}} tables")
    rules = []
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("glob"), str) or not isinstance(row.get("kind"), str):
            raise ValueError(f"{SETTINGS_FILE}: each {name} entry needs string glob and kind")
        rules.append(Rule(row["glob"], row["kind"]))
    return tuple(rules)


def _strings(value: object, name: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise ValueError(f"{SETTINGS_FILE}: {name} must be a list of strings")
    return tuple(value)


def load(root: Path) -> Settings:
    """Settings for `root`; missing keys keep their defaults, unknown sections are kept in `extra`."""
    root = Path(root).resolve()
    path = root / SETTINGS_FILE
    if not path.is_file():
        return Settings(root=root)
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    index, topics, registry = data.get("index", {}), data.get("topics", {}), data.get("registry", {})
    model, service = data.get("model", {}), data.get("service", {})
    base = Settings(root=root)
    values: dict = {"root": root}
    if "include" in index:
        values["include"] = _rules(index["include"], "index.include")
    if "lines" in index:
        values["lines"] = _rules(index["lines"], "index.lines")
    for key, name in (("exclude", "exclude"), ("prune_dirs", "prune_dirs")):
        if key in index:
            values[name] = _strings(index[key], f"index.{key}")
    if "roots" in topics:
        values["topic_roots"] = _strings(topics["roots"], "topics.roots")
    if "notes" in topics:
        values["topic_notes"] = _strings(topics["notes"], "topics.notes")
    scalars = (
        (index, "max_file_bytes", "max_file_bytes", int),
        (topics, "spec_glob", "topic_spec_glob", str),
        (registry, "dir", "registry_dir", str),
        (model, "name", "model", str),
        (model, "cache", "model_cache", str),
        (model, "device", "device", str),
        (service, "host", "host", str),
        (service, "port", "port", int),
        (service, "reindex_seconds", "reindex_seconds", int),
    )
    for table, key, name, kind in scalars:
        if key in table:
            if not isinstance(table[key], kind) or isinstance(table[key], bool):
                raise ValueError(f"{SETTINGS_FILE}: {key} must be {kind.__name__}")
            values[name] = table[key]
    known = {"index", "topics", "registry", "model", "service"}
    values["extra"] = {k: v for k, v in data.items() if k not in known}
    return Settings(**{**base.__dict__, **values})
