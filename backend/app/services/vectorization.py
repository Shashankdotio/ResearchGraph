from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.document import PaperChunk
from app.services.embeddings import generate_passage_embeddings


def embed_document_chunks(
    db: Session,
    document_id: int,
    batch_size: int = 32,
) -> int:
    """Generate and persist embeddings for a document's chunks."""

    chunks = db.scalars(
        select(PaperChunk)
        .where(
            PaperChunk.document_id == document_id,
            PaperChunk.embedding.is_(None),
        )
        .order_by(PaperChunk.chunk_index)
    ).all()

    if not chunks:
        return 0

    vectors = generate_passage_embeddings(
        [chunk.text for chunk in chunks],
        batch_size=batch_size,
    )

    try:
        for chunk, vector in zip(chunks, vectors, strict=True):
            chunk.embedding = vector

        db.commit()

    except Exception:
        db.rollback()
        raise

    return len(chunks)