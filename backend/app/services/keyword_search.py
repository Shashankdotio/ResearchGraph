
import re
from dataclasses import dataclass

from rank_bm25 import BM25Okapi
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.database import PaperRecord
from app.models.document import PaperChunk, PaperDocument


@dataclass(frozen=True)
class KeywordSearchResult:
    chunk_id: int
    paper_id: int
    paper_title: str
    document_id: int
    page_number: int
    chunk_index: int
    text: str
    bm25_score: float


def tokenize(text: str) -> list[str]:
    """Convert text into lowercase word tokens."""
    return re.findall(r"\b\w+\b", text.lower())


def search_keyword_chunks(
    db: Session,
    query: str,
    limit: int = 5,
) -> list[KeywordSearchResult]:
    """Retrieve research passages using BM25 keyword relevance."""

    if not query or not query.strip():
        raise ValueError("Search query cannot be empty.")

    if limit <= 0:
        raise ValueError("Search limit must be positive.")

    query_tokens = tokenize(query)

    if not query_tokens:
        return []

    statement = (
        select(
            PaperChunk.id,
            PaperRecord.id,
            PaperRecord.title,
            PaperDocument.id,
            PaperChunk.page_number,
            PaperChunk.chunk_index,
            PaperChunk.text,
        )
        .join(
            PaperDocument,
            PaperChunk.document_id == PaperDocument.id,
        )
        .join(
            PaperRecord,
            PaperDocument.paper_id == PaperRecord.id,
        )
    )

    rows = db.execute(statement).all()

    if not rows:
        return []

    corpus = [tokenize(row[6]) for row in rows]

    if not any(corpus):
        return []

    bm25 = BM25Okapi(corpus)
    scores = bm25.get_scores(query_tokens)

    ranked_results = sorted(
        zip(rows, scores, strict=True),
        key=lambda item: item[1],
        reverse=True,
    )

    results = []

    for row, score in ranked_results:
        if score <= 0:
            continue

        results.append(
            KeywordSearchResult(
                chunk_id=row[0],
                paper_id=row[1],
                paper_title=row[2],
                document_id=row[3],
                page_number=row[4],
                chunk_index=row[5],
                text=row[6],
                bm25_score=float(score),
            )
        )

        if len(results) >= limit:
            break

    return results
