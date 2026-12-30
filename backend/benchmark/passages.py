"""Stable passage identifiers (design: "Stable passage identifiers").

    passage_id = <document_sha256>:p<page_number>:c<char_start>-<char_end>

The ID depends only on the PDF bytes and the chunker's page and offsets, never
on database IDs. Identical text in two places gets two IDs and one text_sha256.
"""

import hashlib
import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

SHA256_PATTERN = r"[0-9a-f]{64}"
PASSAGE_ID_PATTERN = re.compile(
    rf"({SHA256_PATTERN}):p([1-9][0-9]*):c(0|[1-9][0-9]*)-([1-9][0-9]*)"
)


class Chunk(Protocol):
    """The fields used from app.extraction.chunking.TextChunk."""

    page_number: int
    text: str
    char_start: int
    char_end: int


@dataclass(frozen=True)
class Passage:
    passage_id: str
    paper_id: str
    document_sha256: str
    page_number: int
    char_start: int
    char_end: int
    text_sha256: str
    text: str


def text_sha256(text: str) -> str:
    """SHA-256 of the UTF-8 passage text, with no Unicode normalization."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def make_passage_id(
    document_sha256: str, page_number: int, char_start: int, char_end: int
) -> str:
    if not re.fullmatch(SHA256_PATTERN, document_sha256):
        raise ValueError("document_sha256 must be 64 lowercase hex characters.")
    if page_number < 1:
        raise ValueError("page_number is 1-based.")
    if not 0 <= char_start < char_end:
        raise ValueError("Offsets must satisfy 0 <= char_start < char_end.")

    return f"{document_sha256}:p{page_number}:c{char_start}-{char_end}"


def parse_passage_id(passage_id: str) -> tuple[str, int, int, int]:
    """Return (document_sha256, page_number, char_start, char_end)."""
    match = PASSAGE_ID_PATTERN.fullmatch(passage_id)

    if match is None or int(match[3]) >= int(match[4]):
        raise ValueError(f"Malformed passage_id: {passage_id!r}")

    return match[1], int(match[2]), int(match[3]), int(match[4])


def build_passages(
    paper_id: str, document_sha256: str, chunks: Iterable[Chunk]
) -> list[Passage]:
    """Give chunker output stable IDs. The chunks themselves are not altered.

    Content that must not enter a corpus has to be removed by dropping whole
    chunks. Editing page text first would move offsets and change the IDs.
    """
    passages: dict[str, Passage] = {}

    for chunk in chunks:
        passage_id = make_passage_id(
            document_sha256, chunk.page_number, chunk.char_start, chunk.char_end
        )

        if passage_id in passages:
            raise ValueError(f"Two chunks share the span {passage_id}.")

        passages[passage_id] = Passage(
            passage_id=passage_id,
            paper_id=paper_id,
            document_sha256=document_sha256,
            page_number=chunk.page_number,
            char_start=chunk.char_start,
            char_end=chunk.char_end,
            text_sha256=text_sha256(chunk.text),
            text=chunk.text,
        )

    return list(passages.values())
