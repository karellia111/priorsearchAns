"""Query: a topic list and a file list from dense vectors, and a keyword list for exact names.

Output is a reading list, not a verdict. Scores are cosine similarities (keyword: bm25) with no
calibrated threshold; read the originals.
"""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Callable

import numpy as np

from priorsearch import store
from priorsearch.settings import Settings

TOP_TOPICS = 10
TOP_FILES = 10
TOP_KEYWORD = 10
DENSE_CHUNK_POOL = 1500  # best chunks scanned before collapsing to one hit per file
EXCERPT_CHARS = 400
MAX_QUERY_CHARS = 4000
MAX_RESULTS = 50
NOTE = (
    "Reading list only, not a verdict. topics/files: embedding cosine; keyword: FTS5 bm25 for exact names. "
    "Open the originals; code proves implementation, not that an experiment ran."
)

Exclude = Callable[[str, str], bool]  # (path, chunk text) -> drop?


def _no_exclusion(path: str, text: str) -> bool:
    return False


class Searcher:
    """Holds vectors in memory; reload() after an index update."""

    def __init__(self, settings: Settings, encode: store.Encode) -> None:
        self.settings = settings
        self.encode = encode
        self._lock = threading.Lock()
        self.reload()

    def reload(self) -> None:
        con = store.connect(self.settings.db_path, self.settings.model)
        try:
            chunks, chunk_matrix = store.load_chunks(con)
            topics, topic_matrix = store.load_topics(con)
        finally:
            con.close()
        with self._lock:
            self.chunks, self.chunk_matrix = chunks, chunk_matrix
            self.topics, self.topic_matrix = topics, topic_matrix
            self.by_id = {row[0]: i for i, row in enumerate(chunks)}

    def stats(self) -> dict:
        return {"chunks": len(self.chunks), "topics": len(self.topics)}

    @staticmethod
    def _hit(row: tuple, score: float) -> dict:
        _, path, start, end, kind, text = row
        excerpt = " ".join(text.split())[:EXCERPT_CHARS]
        return {"path": path, "lines": [start, end], "kind": kind, "score": round(score, 4), "excerpt": excerpt}

    def _files(self, qv: np.ndarray, k: int, exclude: Exclude) -> list[dict]:
        scores = self.chunk_matrix @ qv
        seen, out = set(), []
        for i in np.argsort(-scores)[:DENSE_CHUNK_POOL]:
            row = self.chunks[i]
            if row[1] in seen or exclude(row[1], row[5]):
                continue
            seen.add(row[1])
            out.append(self._hit(row, float(scores[i])))
            if len(out) >= k:
                break
        return out

    def _keyword(self, query: str, k: int, exclude: Exclude) -> list[dict]:
        con = sqlite3.connect(f"file:{self.settings.db_path}?mode=ro", uri=True)
        try:
            ranked = store.keyword_search(con, query, DENSE_CHUNK_POOL)
        except sqlite3.OperationalError:
            ranked = []
        finally:
            con.close()
        seen, out = set(), []
        for chunk_id, score in ranked:
            i = self.by_id.get(chunk_id)
            if i is None:
                continue
            row = self.chunks[i]
            if row[1] in seen or exclude(row[1], row[5]):
                continue
            seen.add(row[1])
            out.append(self._hit(row, score))
            if len(out) >= k:
                break
        return out

    def search(
        self,
        query: str,
        k_topics: int = TOP_TOPICS,
        k_files: int = TOP_FILES,
        k_keyword: int = TOP_KEYWORD,
        exclude: Exclude = _no_exclusion,
    ) -> dict:
        query = query.strip()
        if not query or len(query) > MAX_QUERY_CHARS:
            raise ValueError(f"query must be 1..{MAX_QUERY_CHARS} characters")
        k_topics, k_files, k_keyword = (max(0, min(k, MAX_RESULTS)) for k in (k_topics, k_files, k_keyword))
        qv = self.encode([query], store.CHUNK_MAX_TOKENS)[0]
        with self._lock:
            topics = []
            if self.topics and k_topics:
                scores = self.topic_matrix @ qv
                topics = [
                    {"topic": self.topics[i][0], "dirs": self.topics[i][1], "score": round(float(scores[i]), 4)}
                    for i in np.argsort(-scores)[:k_topics]
                ]
            files = self._files(qv, k_files, exclude) if self.chunks and k_files else []
            keyword = self._keyword(query, k_keyword, exclude) if k_keyword else []
        return {"query": query, "topics": topics, "files": files, "keyword": keyword, "note": NOTE}
