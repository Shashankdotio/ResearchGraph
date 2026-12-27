
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.database import PaperRecord
from app.models.document import PaperChunk, PaperDocument
from app.services.embeddings import generate_query_embedding


@dataclass(frozen=True)
class SearchResult:
    chunk_id: int
    paper_id: int
    paper_title: str
    document_id: int
    page_number: int
    chunk_index: int
    text: str
    cosine_distance: float


def search_similar_chunks(
    db: Session,
    query: str,
    limit: int = 5,
) -> list[SearchResult]:
    """Retrieve the most semantically relevant research passages."""

    if not query or not query.strip():
        raise ValueError("Search query cannot be empty.")

    if limit <= 0:
        raise ValueError("Search limit must be positive.")

    query_embedding = generate_query_embedding(query)

    distance = PaperChunk.embedding.cosine_distance(query_embedding)

    statement = (
        select(
            PaperChunk.id,
            PaperRecord.id,
            PaperRecord.title,
            PaperDocument.id,
            PaperChunk.page_number,
            PaperChunk.chunk_index,
            PaperChunk.text,
            distance.label("cosine_distance"),
        )
        .join(
            PaperDocument,
            PaperChunk.document_id == PaperDocument.id,
        )
        .join(
            PaperRecord,
            PaperDocument.paper_id == PaperRecord.id,
        )
        .where(PaperChunk.embedding.is_not(None))
        .order_by(distance.asc())
        .limit(limit)
    )

    rows = db.execute(statement).all()

    return [
        SearchResult(
            chunk_id=row[0],
            paper_id=row[1],
            paper_title=row[2],
            document_id=row[3],
            page_number=row[4],
            chunk_index=row[5],
            text=row[6],
            cosine_distance=float(row[7]),
        )
        for row in rows
    ]
