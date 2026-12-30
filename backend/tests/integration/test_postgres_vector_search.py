"""Vector storage and similarity search against real PostgreSQL and pgvector.

Requires TEST_DATABASE_URL. No embedding model is loaded: every vector is
built by hand, so the expected distances are known exactly.
"""

import math
import random
from uuid import uuid4

import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models.database import PaperRecord
from app.models.document import PaperChunk, PaperDocument
from app.services import semantic_search


pytestmark = pytest.mark.integration

DIMENSIONS = 384


def _vector_with_similarity(similarity: float) -> list[float]:
    """Return a unit vector with the given cosine similarity to QUERY_VECTOR."""
    vector = [0.0] * DIMENSIONS
    vector[0] = similarity
    vector[1] = math.sqrt(1.0 - similarity**2)
    return vector


QUERY_VECTOR = _vector_with_similarity(1.0)


def _create_document(session: Session, title: str) -> tuple[PaperRecord, PaperDocument]:
    paper = PaperRecord(
        source_id=f"integration-{uuid4().hex}",
        title=title,
        authors=["Test Author"],
    )
    session.add(paper)
    session.flush()

    document = PaperDocument(
        paper_id=paper.id,
        original_filename="paper.pdf",
        storage_path=f"integration/{uuid4().hex}.pdf",
        sha256=uuid4().hex + uuid4().hex,
        file_size_bytes=1024,
        page_count=10,
    )
    session.add(document)
    session.flush()
    return paper, document


def _add_chunk(
    session: Session,
    document: PaperDocument,
    chunk_index: int,
    embedding: list[float] | None,
) -> PaperChunk:
    text = f"Passage {uuid4().hex}"
    chunk = PaperChunk(
        document_id=document.id,
        chunk_index=chunk_index,
        page_number=chunk_index + 2,
        text=text,
        char_start=0,
        char_end=len(text),
        embedding=embedding,
    )
    session.add(chunk)
    session.flush()
    return chunk


def _require_no_existing_embeddings(session: Session) -> None:
    """Search covers the whole table, so other embedded rows would skew it."""
    existing = session.scalar(
        select(func.count())
        .select_from(PaperChunk)
        .where(PaperChunk.embedding.is_not(None))
    )
    assert existing == 0, "The test database already contains embedded chunks."


def test_vector_persists(postgres_session: Session) -> None:
    generator = random.Random(1234)
    values = [generator.uniform(-1.0, 1.0) for _ in range(DIMENSIONS)]
    norm = math.sqrt(sum(value**2 for value in values))
    embedding = [value / norm for value in values]

    _, document = _create_document(postgres_session, "Vector persistence")
    chunk_id = _add_chunk(postgres_session, document, 0, embedding).id
    postgres_session.commit()
    postgres_session.expunge_all()

    stored = postgres_session.scalars(
        select(PaperChunk).where(PaperChunk.id == chunk_id)
    ).one()
    stored_dimensions = postgres_session.scalar(
        select(func.vector_dims(PaperChunk.embedding)).where(PaperChunk.id == chunk_id)
    )

    assert stored_dimensions == DIMENSIONS
    assert len(stored.embedding) == DIMENSIONS
    # pgvector stores 32-bit floats.
    assert [float(value) for value in stored.embedding] == pytest.approx(
        embedding, abs=1e-6
    )


def test_cosine_distance_orders_chunks(postgres_session: Session) -> None:
    _, document = _create_document(postgres_session, "Cosine ordering")
    # Inserted out of distance order, so insertion order cannot pass the test.
    similarities = [0.0, 1.0, None, -1.0, 0.6]
    chunk_ids = {
        similarity: _add_chunk(
            postgres_session,
            document,
            index,
            None if similarity is None else _vector_with_similarity(similarity),
        ).id
        for index, similarity in enumerate(similarities)
    }
    postgres_session.commit()

    distance = PaperChunk.embedding.cosine_distance(QUERY_VECTOR)
    rows = postgres_session.execute(
        select(PaperChunk.id, distance)
        .where(PaperChunk.document_id == document.id)
        .where(PaperChunk.embedding.is_not(None))
        .order_by(distance)
    ).all()

    assert [row[0] for row in rows] == [
        chunk_ids[similarity] for similarity in (1.0, 0.6, 0.0, -1.0)
    ]
    assert [row[1] for row in rows] == pytest.approx([0.0, 0.4, 1.0, 2.0], abs=1e-6)


def test_search_similar_chunks_returns_provenance(
    postgres_session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    _require_no_existing_embeddings(postgres_session)
    queries: list[str] = []

    def fake_query_embedding(query: str) -> list[float]:
        queries.append(query)
        return QUERY_VECTOR

    monkeypatch.setattr(
        semantic_search, "generate_query_embedding", fake_query_embedding
    )

    # Two papers, so a wrong join would attribute a passage to the wrong one.
    first_paper, first_document = _create_document(postgres_session, "First paper")
    second_paper, second_document = _create_document(postgres_session, "Second paper")
    middle = _add_chunk(
        postgres_session, first_document, 0, _vector_with_similarity(0.6)
    )
    farthest = _add_chunk(
        postgres_session, first_document, 1, _vector_with_similarity(0.0)
    )
    _add_chunk(postgres_session, first_document, 2, None)
    closest = _add_chunk(
        postgres_session, second_document, 3, _vector_with_similarity(1.0)
    )
    postgres_session.commit()

    everything = semantic_search.search_similar_chunks(
        postgres_session, "wearable sensors", limit=10
    )
    limited = semantic_search.search_similar_chunks(
        postgres_session, "wearable sensors", limit=2
    )

    expected = [
        (closest, second_paper, second_document, 0.0),
        (middle, first_paper, first_document, 0.4),
        (farthest, first_paper, first_document, 1.0),
    ]
    assert len(everything) == len(expected)  # the NULL embedding is excluded
    for result, (chunk, paper, document, distance) in zip(everything, expected):
        assert result == semantic_search.SearchResult(
            chunk_id=chunk.id,
            paper_id=paper.id,
            paper_title=paper.title,
            document_id=document.id,
            page_number=chunk.page_number,
            chunk_index=chunk.chunk_index,
            text=chunk.text,
            cosine_distance=pytest.approx(distance, abs=1e-6),
        )
    assert limited == everything[:2]
    assert queries == ["wearable sensors", "wearable sensors"]


@pytest.mark.parametrize(
    ("query", "limit", "message"),
    [
        ("", 5, "query cannot be empty"),
        ("   \n\t", 5, "query cannot be empty"),
        ("wearable sensors", 0, "limit must be positive"),
        ("wearable sensors", -1, "limit must be positive"),
    ],
)
def test_search_rejects_invalid_input(
    postgres_session: Session,
    monkeypatch: pytest.MonkeyPatch,
    query: str,
    limit: int,
    message: str,
) -> None:
    def unexpected_inference(_: str) -> list[float]:
        pytest.fail("Invalid input must be rejected before embedding the query.")

    monkeypatch.setattr(
        semantic_search, "generate_query_embedding", unexpected_inference
    )

    with pytest.raises(ValueError, match=message):
        semantic_search.search_similar_chunks(postgres_session, query, limit=limit)
