"""Persistence and constraint tests against the real PostgreSQL schema.

Requires TEST_DATABASE_URL. See conftest.py for isolation and safety rules.
"""

from uuid import uuid4

import pytest
from sqlalchemy import delete, func, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.models.database import PaperRecord
from app.models.document import PaperChunk, PaperDocument


pytestmark = pytest.mark.integration


def _unique_hash() -> str:
    """Return a unique 64-character string shaped like a SHA-256 digest."""
    return uuid4().hex + uuid4().hex


def _build_paper(**overrides: object) -> PaperRecord:
    values: dict[str, object] = {
        "source_id": f"integration-{uuid4().hex}",
        "title": "Integration test paper",
        "authors": ["Test Author"],
    }
    return PaperRecord(**(values | overrides))


def _build_document(paper_id: int, **overrides: object) -> PaperDocument:
    values: dict[str, object] = {
        "paper_id": paper_id,
        "original_filename": "paper.pdf",
        "storage_path": f"integration/{uuid4().hex}.pdf",
        "sha256": _unique_hash(),
        "file_size_bytes": 1024,
        "page_count": 3,
    }
    return PaperDocument(**(values | overrides))


def _build_chunk(document_id: int, **overrides: object) -> PaperChunk:
    values: dict[str, object] = {
        "document_id": document_id,
        "chunk_index": 0,
        "page_number": 1,
        "text": "A passage from the paper.",
        "char_start": 0,
        "char_end": 25,
    }
    return PaperChunk(**(values | overrides))


def _save(session: Session, record):
    """Commit one record and return it."""
    session.add(record)
    session.commit()
    return record


def _reload(session: Session, model, record_id: int):
    """Read a record again from PostgreSQL, bypassing the identity map."""
    session.expunge_all()
    return session.scalars(select(model).where(model.id == record_id)).one()


def _count(session: Session, model, *conditions) -> int:
    return session.scalar(select(func.count()).select_from(model).where(*conditions))


def _assert_rejected(session: Session, record, constraint_name: str) -> None:
    """Check that the named constraint rejects a record.

    The insert runs in its own savepoint, which is rolled back on failure.
    """
    with pytest.raises(IntegrityError) as error:
        with session.begin_nested():
            session.add(record)

    assert error.value.orig.diag.constraint_name == constraint_name


def test_paper_persists(postgres_session: Session) -> None:
    fields = {
        "source_id": f"integration-{uuid4().hex}",
        "title": "Transformers and LSTMs for wearable sensor data",
        "abstract": "An abstract.",
        "publication_year": 2025,
        "doi": "10.0000/example",
        "venue": "Example Venue",
        "source_url": "https://example.org/paper",
    }
    paper_id = _save(postgres_session, _build_paper(**fields)).id

    stored = _reload(postgres_session, PaperRecord, paper_id)

    assert {name: getattr(stored, name) for name in fields} == fields
    assert stored.created_at.tzinfo is not None


def test_authors_are_stored_as_jsonb(postgres_session: Session) -> None:
    authors = ["Ada Lovelace", "Émile Borel", 'Name with "quotes", and commas']
    paper_id = _save(postgres_session, _build_paper(authors=authors)).id

    stored = _reload(postgres_session, PaperRecord, paper_id)
    column_type, author_count = postgres_session.execute(
        text(
            "SELECT pg_typeof(authors)::text, jsonb_array_length(authors) "
            "FROM papers WHERE id = :id"
        ),
        {"id": paper_id},
    ).one()

    assert stored.authors == authors
    assert (column_type, author_count) == ("jsonb", len(authors))


def test_duplicate_source_id_is_rejected(postgres_session: Session) -> None:
    paper = _save(postgres_session, _build_paper())

    _assert_rejected(
        postgres_session,
        _build_paper(source_id=paper.source_id),
        "ix_papers_source_id",
    )

    same_source = PaperRecord.source_id == paper.source_id
    assert _count(postgres_session, PaperRecord, same_source) == 1
    _save(postgres_session, _build_paper())


def test_document_persists(postgres_session: Session) -> None:
    paper_id = _save(postgres_session, _build_paper()).id
    fields = {
        "paper_id": paper_id,
        "original_filename": "study.pdf",
        "storage_path": "integration/study.pdf",
        "sha256": _unique_hash(),
        "file_size_bytes": 2048,
        "page_count": 12,
    }
    document_id = _save(postgres_session, _build_document(**fields)).id

    stored = _reload(postgres_session, PaperDocument, document_id)

    assert {name: getattr(stored, name) for name in fields} == fields
    assert stored.content_type == "application/pdf"
    assert stored.created_at.tzinfo is not None


def test_duplicate_document_hash_is_rejected(postgres_session: Session) -> None:
    paper_id = _save(postgres_session, _build_paper()).id
    document = _save(postgres_session, _build_document(paper_id))

    _assert_rejected(
        postgres_session,
        _build_document(paper_id, sha256=document.sha256),
        "uq_paper_document_hash",
    )

    of_paper = PaperDocument.paper_id == paper_id
    assert _count(postgres_session, PaperDocument, of_paper) == 1


def test_chunk_persists(postgres_session: Session) -> None:
    paper_id = _save(postgres_session, _build_paper()).id
    document_id = _save(postgres_session, _build_document(paper_id)).id
    fields = {
        "document_id": document_id,
        "chunk_index": 4,
        "page_number": 3,
        "text": "F1 rose to 0.91 — a 4 % gain over the LSTM baseline.\n(Table 2)",
        "char_start": 1200,
        "char_end": 1262,
    }
    chunk_id = _save(postgres_session, _build_chunk(**fields)).id

    stored = _reload(postgres_session, PaperChunk, chunk_id)

    assert {name: getattr(stored, name) for name in fields} == fields
    assert stored.embedding is None


def test_duplicate_chunk_index_is_rejected(postgres_session: Session) -> None:
    paper_id = _save(postgres_session, _build_paper()).id
    document_id = _save(postgres_session, _build_document(paper_id)).id
    _save(postgres_session, _build_chunk(document_id))

    _assert_rejected(
        postgres_session,
        _build_chunk(document_id, text="A different passage."),
        "uq_document_chunk_index",
    )

    of_document = PaperChunk.document_id == document_id
    assert _count(postgres_session, PaperChunk, of_document) == 1


def test_deleting_paper_cascades_in_database(postgres_session: Session) -> None:
    paper_ids, document_ids = [], []
    for _ in range(2):
        paper_id = _save(postgres_session, _build_paper()).id
        document_id = _save(postgres_session, _build_document(paper_id)).id
        for chunk_index in range(2):
            _save(
                postgres_session,
                _build_chunk(document_id, chunk_index=chunk_index),
            )
        paper_ids.append(paper_id)
        document_ids.append(document_id)

    # A Core DELETE on the table, so only the database can remove child rows.
    papers = PaperRecord.__table__
    postgres_session.execute(delete(papers).where(papers.c.id == paper_ids[0]))
    postgres_session.commit()
    postgres_session.expunge_all()

    remaining = [
        (
            _count(postgres_session, PaperRecord, PaperRecord.id == paper_id),
            _count(postgres_session, PaperDocument, PaperDocument.id == document_id),
            _count(postgres_session, PaperChunk, PaperChunk.document_id == document_id),
        )
        for paper_id, document_id in zip(paper_ids, document_ids)
    ]

    # The deleted paper is gone with its children; the other one is untouched.
    assert remaining == [(0, 0, 0), (1, 1, 2)]
