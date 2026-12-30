
import pytest

from sqlalchemy import select

from app.database import (
    Base,
    create_database_engine,
    create_session_factory,
)
from app.models.database import PaperRecord
from app.models.document import PaperDocument, PaperChunk
from app.services import vectorization


def create_test_database(tmp_path):
    """Create an isolated SQLite database for each test."""
    database_url = f"sqlite:///{tmp_path / 'test.db'}"

    engine = create_database_engine(database_url)
    Base.metadata.create_all(engine)

    session_factory = create_session_factory(engine)
    db = session_factory()

    return engine, db


def create_test_document(db):
    """Create a paper, document, and two text chunks."""
    paper = PaperRecord(
        source_id="arxiv:vector-test-001",
        title="Vectorization Test Paper",
    )
    db.add(paper)
    db.flush()

    document = PaperDocument(
        paper_id=paper.id,
        original_filename="vector-test.pdf",
        storage_path="storage/vector-test.pdf",
        sha256="test-sha256-vectorization",
        content_type="application/pdf",
        file_size_bytes=1024,
        page_count=1,
    )
    db.add(document)
    db.flush()

    chunks = [
        PaperChunk(
            document_id=document.id,
            chunk_index=0,
            page_number=1,
            text="Transformers use attention mechanisms.",
            char_start=0,
            char_end=40,
        ),
        PaperChunk(
            document_id=document.id,
            chunk_index=1,
            page_number=1,
            text="Neural networks learn representations.",
            char_start=40,
            char_end=80,
        ),
    ]

    db.add_all(chunks)
    db.commit()
    db.refresh(document)

    return document


def test_embed_document_chunks_saves_embeddings(
    tmp_path, monkeypatch
):
    engine, db = create_test_database(tmp_path)

    try:
        document = create_test_document(db)

        def fake_embeddings(texts, batch_size=32):
            assert len(texts) == 2
            return [
                [0.1] * 384,
                [0.2] * 384,
            ]

        monkeypatch.setattr(
            vectorization,
            "generate_passage_embeddings",
            fake_embeddings,
        )

        result = vectorization.embed_document_chunks(
            db,
            document.id,
        )

        assert result == 2

        chunks = db.scalars(
            select(PaperChunk)
            .where(PaperChunk.document_id == document.id)
            .order_by(PaperChunk.chunk_index)
        ).all()

        assert len(chunks) == 2
        assert len(chunks[0].embedding) == 384
        assert len(chunks[1].embedding) == 384
        assert chunks[0].embedding[0] == pytest.approx(0.1)
        assert chunks[1].embedding[0] == pytest.approx(0.2)

    finally:
        db.close()
        engine.dispose()


def test_embed_document_chunks_skips_existing_embeddings(
    tmp_path, monkeypatch
):
    engine, db = create_test_database(tmp_path)

    try:
        document = create_test_document(db)

        chunks = db.scalars(
            select(PaperChunk)
            .where(PaperChunk.document_id == document.id)
            .order_by(PaperChunk.chunk_index)
        ).all()

        chunks[0].embedding = [0.5] * 384
        db.commit()

        def fake_embeddings(texts, batch_size=32):
            assert len(texts) == 1
            assert "Neural networks" in texts[0]
            return [[0.2] * 384]

        monkeypatch.setattr(
            vectorization,
            "generate_passage_embeddings",
            fake_embeddings,
        )

        result = vectorization.embed_document_chunks(
            db,
            document.id,
        )

        assert result == 1

        db.refresh(chunks[0])
        db.refresh(chunks[1])

        assert chunks[0].embedding[0] == pytest.approx(0.5)
        assert chunks[1].embedding[0] == pytest.approx(0.2)

    finally:
        db.close()
        engine.dispose()


def test_embed_document_chunks_returns_zero_for_missing_document(
    tmp_path, monkeypatch
):
    engine, db = create_test_database(tmp_path)

    try:
        def should_not_run(*args, **kwargs):
            pytest.fail("Embedding generation should not be called")

        monkeypatch.setattr(
            vectorization,
            "generate_passage_embeddings",
            should_not_run,
        )

        result = vectorization.embed_document_chunks(
            db,
            document_id=999,
        )

        assert result == 0

    finally:
        db.close()
        engine.dispose()


def test_embed_document_chunks_propagates_embedding_failure(
    tmp_path, monkeypatch
):
    engine, db = create_test_database(tmp_path)

    try:
        document = create_test_document(db)

        def failing_embeddings(texts, batch_size=32):
            raise RuntimeError("Embedding model failed")

        monkeypatch.setattr(
            vectorization,
            "generate_passage_embeddings",
            failing_embeddings,
        )

        with pytest.raises(RuntimeError, match="Embedding model failed"):
            vectorization.embed_document_chunks(db, document.id)

        chunks = db.scalars(
            select(PaperChunk)
            .where(PaperChunk.document_id == document.id)
        ).all()

        assert len(chunks) == 2
        assert all(chunk.embedding is None for chunk in chunks)

    finally:
        db.close()
        engine.dispose()


def test_embed_document_chunks_rolls_back_when_commit_fails(
    tmp_path, monkeypatch
):
    engine, db = create_test_database(tmp_path)

    try:
        document = create_test_document(db)

        def fake_embeddings(texts, batch_size=32):
            return [[0.1] * 384, [0.2] * 384]

        def failing_commit():
            # Send the updates to the database first, so that only a
            # rollback can undo them.
            db.flush()
            raise RuntimeError("Database commit failed")

        rollbacks = []
        real_rollback = db.rollback

        def tracked_rollback():
            rollbacks.append(True)
            real_rollback()

        monkeypatch.setattr(
            vectorization,
            "generate_passage_embeddings",
            fake_embeddings,
        )
        monkeypatch.setattr(db, "commit", failing_commit)
        monkeypatch.setattr(db, "rollback", tracked_rollback)

        with pytest.raises(RuntimeError, match="Database commit failed"):
            vectorization.embed_document_chunks(db, document.id)

        assert rollbacks == [True]

        # Query the same session: without a rollback it would still see
        # the flushed embeddings inside its open transaction.
        chunks = db.scalars(
            select(PaperChunk)
            .where(PaperChunk.document_id == document.id)
        ).all()

        assert len(chunks) == 2
        assert all(chunk.embedding is None for chunk in chunks)

    finally:
        db.close()
        engine.dispose()
