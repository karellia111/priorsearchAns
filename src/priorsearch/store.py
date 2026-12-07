"""SQLite store: chunks with float16 embeddings, an FTS5 table for exact names, and topic vectors.

Incremental: a file is re-chunked only when its sha256 changes, and only chunks without a
vector are embedded, so an interrupted run resumes where it stopped.
"""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from priorsearch.corpus import Chunk, chunk_source, discover_sources, discover_topics, embed_text, read_text
from priorsearch.settings import Settings

Encode = Callable[[Sequence[str], int], np.ndarray]  # (texts, max_tokens) -> normalized float32 rows
SCHEMA_VERSION = "1"
CHUNK_MAX_TOKENS = 512
TOPIC_MAX_TOKENS = 2048
EMBED_COMMIT_EVERY = 2048  # chunks embedded between commits, so an interrupted run resumes
MAX_KEYWORD_TERMS = 16
_TOKEN = re.compile(r"\w+", re.UNICODE)


def connect(db_path: Path, model: str) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db_path, timeout=60)
    con.execute("PRAGMA journal_mode=WAL")
    con.executescript(
        """
        CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS files (path TEXT PRIMARY KEY, sha256 TEXT NOT NULL, kind TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS chunks (
            id TEXT PRIMARY KEY, path TEXT NOT NULL, start_line INTEGER, end_line INTEGER,
            kind TEXT NOT NULL, text TEXT NOT NULL, emb BLOB);
        CREATE INDEX IF NOT EXISTS chunks_path ON chunks(path);
        CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(id UNINDEXED, path, text, tokenize='unicode61');
        CREATE TABLE IF NOT EXISTS topics (
            name TEXT PRIMARY KEY, dirs TEXT NOT NULL, sha256 TEXT NOT NULL, text TEXT NOT NULL, emb BLOB);
        """
    )
    meta = dict(con.execute("SELECT key, value FROM meta"))
    if not meta:
        con.execute("INSERT INTO meta VALUES ('schema', ?), ('model', ?)", (SCHEMA_VERSION, model))
        con.commit()
    elif meta.get("schema") != SCHEMA_VERSION or meta.get("model") != model:
        con.close()
        raise RuntimeError(
            f"index at {db_path} was built with schema {meta.get('schema')!r} / model {meta.get('model')!r}; "
            f"this run uses {SCHEMA_VERSION!r} / {model!r}. Delete the file and run `priorsearch index`."
        )
    return con


def _to_blob(vector: np.ndarray) -> bytes:
    return np.asarray(vector, dtype=np.float16).tobytes()


def _delete_path(con: sqlite3.Connection, path: str) -> None:
    con.execute("DELETE FROM chunks WHERE path = ?", (path,))
    con.execute("DELETE FROM chunks_fts WHERE path = ?", (path,))
    con.execute("DELETE FROM files WHERE path = ?", (path,))


def _insert_chunks(con: sqlite3.Connection, chunks: Sequence[Chunk]) -> None:
    con.executemany(
        "INSERT OR REPLACE INTO chunks(id, path, start_line, end_line, kind, text, emb) VALUES (?,?,?,?,?,?,NULL)",
        [(c.id, c.path, c.start_line, c.end_line, c.kind, c.text) for c in chunks],
    )
    con.executemany("INSERT INTO chunks_fts(id, path, text) VALUES (?,?,?)", [(c.id, c.path, c.text) for c in chunks])


def sync_files(con: sqlite3.Connection, settings: Settings) -> dict:
    """Bring chunk rows in line with the repository (no embedding)."""
    existing = {path: (sha, kind) for path, sha, kind in con.execute("SELECT path, sha256, kind FROM files")}
    seen, updated, errors = set(), 0, []
    for source in discover_sources(settings):
        try:
            digest, text = read_text(settings.root, source.relative)
        except (OSError, ValueError) as error:
            errors.append(f"{source.relative}: {type(error).__name__}")
            continue
        seen.add(source.relative)
        old_sha, old_kind = existing.get(source.relative, (None, None))
        if old_sha == digest:
            if old_kind != source.kind:  # relabel only; vectors stay valid
                con.execute("UPDATE files SET kind = ? WHERE path = ?", (source.kind, source.relative))
                con.execute("UPDATE chunks SET kind = ? WHERE path = ?", (source.kind, source.relative))
            continue
        _delete_path(con, source.relative)
        con.execute("INSERT INTO files VALUES (?,?,?)", (source.relative, digest, source.kind))
        _insert_chunks(con, chunk_source(source, text))
        updated += 1
    removed = sorted(set(existing) - seen)
    for path in removed:
        _delete_path(con, path)
    con.commit()
    return {"files": len(seen), "updated": updated, "removed": len(removed), "errors": errors}


def embed_pending(con: sqlite3.Connection, encode: Encode) -> int:
    rows = con.execute("SELECT id, path, start_line, end_line, kind, text FROM chunks WHERE emb IS NULL").fetchall()
    rows.sort(key=lambda r: len(r[5]))
    for start in range(0, len(rows), EMBED_COMMIT_EVERY):
        block = rows[start : start + EMBED_COMMIT_EVERY]
        vectors = encode([embed_text(Chunk(*r)) for r in block], CHUNK_MAX_TOKENS)
        con.executemany(
            "UPDATE chunks SET emb = ? WHERE id = ?", [(_to_blob(v), r[0]) for v, r in zip(vectors, block, strict=True)]
        )
        con.commit()
    return len(rows)


def sync_topics(con: sqlite3.Connection, settings: Settings, encode: Encode) -> int:
    known = dict(con.execute("SELECT name, sha256 FROM topics WHERE emb IS NOT NULL"))
    topics = discover_topics(settings)
    stale = [t for t in topics if known.get(t.name) != t.sha256]
    if stale:
        vectors = encode([t.text for t in stale], TOPIC_MAX_TOKENS)
        con.executemany(
            "INSERT OR REPLACE INTO topics VALUES (?,?,?,?,?)",
            [(t.name, json.dumps(t.dirs), t.sha256, t.text, _to_blob(v)) for t, v in zip(stale, vectors, strict=True)],
        )
    names = {t.name for t in topics}
    con.executemany("DELETE FROM topics WHERE name = ?", [(n,) for n in set(known) - names])
    con.commit()
    return len(stale)


def update(settings: Settings, encode: Encode) -> dict:
    con = connect(settings.db_path, settings.model)
    try:
        stats = sync_files(con, settings)
        stats["embedded"] = embed_pending(con, encode)
        stats["topics_embedded"] = sync_topics(con, settings, encode)
    finally:
        con.close()
    return stats


def _matrix(vectors: list[np.ndarray]) -> np.ndarray:
    return np.vstack(vectors).astype(np.float32) if vectors else np.zeros((0, 0), np.float32)


def load_chunks(con: sqlite3.Connection) -> tuple[list[tuple], np.ndarray]:
    rows = con.execute("SELECT id, path, start_line, end_line, kind, text, emb FROM chunks WHERE emb IS NOT NULL")
    meta, vectors = [], []
    for r in rows:
        meta.append(r[:6])
        vectors.append(np.frombuffer(r[6], dtype=np.float16))
    return meta, _matrix(vectors)


def load_topics(con: sqlite3.Connection) -> tuple[list[tuple[str, list[str]]], np.ndarray]:
    rows = con.execute("SELECT name, dirs, emb FROM topics WHERE emb IS NOT NULL ORDER BY name").fetchall()
    meta = [(r[0], json.loads(r[1])) for r in rows]
    return meta, _matrix([np.frombuffer(r[2], dtype=np.float16) for r in rows])


def keyword_query(text: str) -> str:
    tokens = list(dict.fromkeys(_TOKEN.findall(text.casefold())))[:MAX_KEYWORD_TERMS]
    return " OR ".join(f'"{t}"*' for t in tokens)


def keyword_search(con: sqlite3.Connection, text: str, limit: int) -> list[tuple[str, float]]:
    """(chunk id, bm25 score) best first; bm25 is negative in SQLite, flipped here."""
    expression = keyword_query(text)
    if not expression:
        return []
    rows = con.execute(
        "SELECT id, bm25(chunks_fts) AS r FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY r LIMIT ?",
        (expression, limit),
    )
    return [(str(i), -float(r)) for i, r in rows]
