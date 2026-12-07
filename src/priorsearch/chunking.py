"""Split files into line-numbered chunks: Markdown by heading, code by 80-line blocks, JSONL by line."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

MAX_CHUNK_CHARS = 4_000
CODE_CHUNK_LINES = 80
LINE_RECORD_CHARS = 3_000
_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+")


@dataclass(frozen=True)
class Piece:
    start_line: int
    end_line: int
    text: str


def _make(lines: Sequence[tuple[int, str]]) -> Piece:
    return Piece(lines[0][0], lines[-1][0], "\n".join(line for _, line in lines))


def _bounded(lines: Sequence[tuple[int, str]]) -> Iterator[Piece]:
    """Group consecutive lines into pieces of at most MAX_CHUNK_CHARS; split over-long lines."""
    pending: list[tuple[int, str]] = []
    size = 0
    for number, line in lines:
        if len(line) > MAX_CHUNK_CHARS:
            if pending:
                yield _make(pending)
                pending, size = [], 0
            for offset in range(0, len(line), MAX_CHUNK_CHARS):
                yield Piece(number, number, line[offset : offset + MAX_CHUNK_CHARS])
            continue
        added = len(line) + (1 if pending else 0)
        if pending and size + added > MAX_CHUNK_CHARS:
            yield _make(pending)
            pending, size, added = [], 0, len(line)
        pending.append((number, line))
        size += added
    if pending:
        yield _make(pending)


def markdown_pieces(text: str) -> tuple[Piece, ...]:
    sections: list[list[tuple[int, str]]] = []
    current: list[tuple[int, str]] = []
    for item in enumerate(text.splitlines(), start=1):
        if current and _HEADING.match(item[1]):
            sections.append(current)
            current = []
        current.append(item)
    if current:
        sections.append(current)
    return tuple(piece for section in sections for piece in _bounded(section) if piece.text.strip())


def code_pieces(text: str) -> tuple[Piece, ...]:
    lines = text.splitlines()
    pieces: list[Piece] = []
    for offset in range(0, len(lines), CODE_CHUNK_LINES):
        numbered = list(enumerate(lines[offset : offset + CODE_CHUNK_LINES], start=offset + 1))
        pieces.extend(piece for piece in _bounded(numbered) if piece.text.strip())
    return tuple(pieces)


def line_pieces(text: str) -> tuple[Piece, ...]:
    return tuple(
        Piece(number, number, line[:LINE_RECORD_CHARS])
        for number, line in enumerate(text.splitlines(), start=1)
        if line.strip()
    )


def piece_id(relative: str, piece: Piece) -> str:
    value = f"{relative}\0{piece.start_line}\0{piece.end_line}\0{piece.text}"
    return hashlib.sha256(value.encode("utf-8")).hexdigest()
