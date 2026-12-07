"""What gets indexed: files as chunks, and topic folders as whole documents. Standard library only.

Never indexed: dot paths (including .env and .git), symlinks, files over `max_file_bytes`,
paths matching `exclude` (default: anything with "holdout" in it), and the state folder.
"""

from __future__ import annotations

import ast
import hashlib
import os
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from priorsearch.chunking import code_pieces, line_pieces, markdown_pieces, piece_id
from priorsearch.settings import Rule, Settings, matches

CHUNK_EMBED_CHARS = 3_000  # "<path>\n<text>" handed to the embedder
TOPIC_FILE_CHARS = 2_500
TOPIC_MIN_DOC_CHARS = 800  # below this, module docstrings are appended
TOPIC_DOCSTRING_FILES = 12
TOPIC_DOCSTRING_CHARS = 300
TOPIC_SPEC_DOCS = 3
TOPIC_SPEC_CHARS = 1_500
TOPIC_TEXT_CHARS = 6_000


@dataclass(frozen=True)
class Source:
    relative: str
    kind: str
    per_line: bool = False


@dataclass(frozen=True)
class Chunk:
    id: str
    path: str
    start_line: int
    end_line: int
    kind: str
    text: str


@dataclass(frozen=True)
class Topic:
    name: str
    dirs: tuple[str, ...]
    text: str
    sha256: str


def _skip_dir(settings: Settings, name: str, relative: str) -> bool:
    return (
        name.startswith(".")
        or name in settings.prune_dirs
        or settings.excluded(relative)
        or settings.excluded(relative + "/")
    )


def walk_files(settings: Settings) -> Iterator[str]:
    """Repository-relative POSIX paths of candidate files, hidden and pruned folders skipped."""
    root = settings.root
    for current, dirs, files in os.walk(root, followlinks=False):
        base = Path(current).relative_to(root).as_posix()
        prefix = "" if base == "." else base + "/"
        dirs[:] = sorted(d for d in dirs if not (Path(current, d).is_symlink() or _skip_dir(settings, d, prefix + d)))
        for name in sorted(files):
            if not name.startswith("."):
                yield prefix + name


def _rule_for(rules: tuple[Rule, ...], relative: str) -> Rule | None:
    return next((rule for rule in rules if matches(rule.glob, relative)), None)


def discover_sources(settings: Settings) -> tuple[Source, ...]:
    """Line rules win over include rules; the first matching rule names the kind."""
    sources = []
    for relative in walk_files(settings):
        if settings.excluded(relative):
            continue
        path = settings.root / relative
        if path.is_symlink() or not path.is_file() or path.stat().st_size > settings.max_file_bytes:
            continue
        line_rule = _rule_for(settings.lines, relative)
        rule = line_rule or _rule_for(settings.include, relative)
        if rule is not None:
            sources.append(Source(relative, rule.kind, per_line=line_rule is not None))
    return tuple(sources)


def read_text(root: Path, relative: str) -> tuple[str, str]:
    """(sha256 of bytes, decoded text). Refuses paths that resolve outside the repository."""
    path = (root / relative).resolve(strict=True)
    path.relative_to(root.resolve())
    raw = path.read_bytes()
    return hashlib.sha256(raw).hexdigest(), raw.decode("utf-8-sig", errors="replace")


def chunk_source(source: Source, text: str) -> tuple[Chunk, ...]:
    if source.per_line:
        pieces = line_pieces(text)
    elif source.relative.endswith((".md", ".markdown", ".txt", ".rst")):
        pieces = markdown_pieces(text)
    else:
        pieces = code_pieces(text)
    return tuple(
        Chunk(piece_id(source.relative, p), source.relative, p.start_line, p.end_line, source.kind, p.text)
        for p in pieces
    )


def embed_text(chunk: Chunk) -> str:
    """Path line first: folder names often carry the topic name."""
    return f"{chunk.path}\n{chunk.text}"[:CHUNK_EMBED_CHARS]


def topic_dirs(settings: Settings) -> dict[str, list[Path]]:
    """Folders matching `topics.roots`, grouped by folder name (same name in two places = one topic)."""
    root = settings.root
    folders: dict[str, list[Path]] = {}
    for pattern in settings.topic_roots:
        for folder in sorted(root.glob(pattern)):
            relative = folder.relative_to(root).as_posix()
            hidden = any(part.startswith(".") for part in Path(relative).parts)
            if not folder.is_dir() or folder.is_symlink() or hidden:
                continue
            if folder.name in settings.prune_dirs or settings.excluded(relative) or settings.excluded(relative + "/"):
                continue
            if folder not in folders.get(folder.name, []):
                folders.setdefault(folder.name, []).append(folder)
    return folders


def _docstrings(folder: Path) -> list[str]:
    parts = []
    for f in sorted(folder.glob("*.py"))[:TOPIC_DOCSTRING_FILES]:
        if f.is_symlink():
            continue
        try:
            doc = ast.get_docstring(ast.parse(f.read_text(encoding="utf-8", errors="replace"))) or ""
        except SyntaxError:
            doc = ""
        parts.append(f"{f.name}: {doc[:TOPIC_DOCSTRING_CHARS]}")
    return parts


def topic_text(settings: Settings, name: str, dirs: list[Path]) -> str:
    """Folder notes first, module docstrings when notes are thin, then heads of spec documents."""
    parts = [f"topic: {name}"]
    for d in dirs:
        for file_name in settings.topic_notes:
            f = d / file_name
            if f.is_file() and not f.is_symlink():
                parts.append(f.read_text(encoding="utf-8", errors="replace")[:TOPIC_FILE_CHARS])
        if len("".join(parts)) < TOPIC_MIN_DOC_CHARS:
            parts.extend(_docstrings(d))
    if settings.topic_spec_glob:
        pattern = settings.topic_spec_glob.replace("{name}", name)
        for f in sorted(settings.root.glob(pattern))[:TOPIC_SPEC_DOCS]:
            if f.is_file() and not f.is_symlink():
                parts.append(f.read_text(encoding="utf-8", errors="replace")[:TOPIC_SPEC_CHARS])
    return "\n".join(parts)[:TOPIC_TEXT_CHARS]


def discover_topics(settings: Settings) -> tuple[Topic, ...]:
    topics = []
    for name, dirs in sorted(topic_dirs(settings).items()):
        text = topic_text(settings, name, dirs)
        relative = tuple(d.relative_to(settings.root).as_posix() for d in dirs)
        topics.append(Topic(name, relative, text, hashlib.sha256(text.encode()).hexdigest()))
    return tuple(topics)
