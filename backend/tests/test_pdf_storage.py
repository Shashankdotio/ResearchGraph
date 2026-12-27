
import pymupdf
import pytest

from sqlalchemy import select

from app.database import Base, create_database_engine, create_session_factory
from app.models.database import PaperRecord
from app.models.document import PaperDocument, PaperChunk
from app.services import pdf_storage
from app.services.pdf_storage import (
    DuplicateDocumentError,
    store_pdf,
)


def create_test_database(tmp_path):
    """Create an isolated SQLite database for each test."""
    database_url = f"sqlite:///{tmp_path / 'test.db'}"

    engine = create_database_engine(database_url)
    Base.metadata.create_all(engine)

    session_factory = create_session_factory(engine)
    db = session_factory()

    return engine, db


def create_test_pdf(path):
    """Create a small PDF containing extractable text."""
    document = pymupdf.open()
    page = document.new_page()

    text = (
        "Transformers use attention mechanisms for sequence modeling. "
        * 40
    )

    page.insert_textbox(
        (50, 50, 545, 790),
        text,
        fontsize=10,
    )

    document.save(path)
    document.close()


def create_test_paper(db):
    """Insert a paper that can own the uploaded PDF."""
    paper = PaperRecord(
        source_id="arxiv:test-storage-001",
        title="ResearchGraph PDF Storage Test",
    )

    db.add(paper)
    db.commit()
    db.refresh(paper)

    return paper


def configure_test_storage(monkeypatch, tmp_path):
    """Redirect PDF storage to the temporary test directory."""
    storage_dir = tmp_path / "storage" / "papers"
    project_root = tmp_path

    monkeypatch.setattr(pdf_storage, "STORAGE_DIR", storage_dir)
    monkeypatch.setattr(pdf_storage, "PROJECT_ROOT", project_root)

    return storage_dir


def test_store_pdf_saves_file_metadata_and_chunks(
    tmp_path, monkeypatch
):
    engine, db = create_test_database(tmp_path)
    storage_dir = configure_test_storage(monkeypatch, tmp_path)

    try:
        paper = create_test_paper(db)

        pdf_path = tmp_path / "transformer-paper.pdf"
        create_test_pdf(pdf_path)

        document = store_pdf(
            db=db,
            paper_id=paper.id,
            file_path=pdf_path,
        )

        assert document.id is not None
        assert document.paper_id == paper.id
        assert document.original_filename == "transformer-paper.pdf"
        assert document.sha256 is not None
        assert document.file_size_bytes > 0
        assert document.page_count == 1

        stored_path = tmp_path / document.storage_path

        assert stored_path.exists()
        assert stored_path.parent == storage_dir

        chunks = db.scalars(
            select(PaperChunk).where(
                PaperChunk.document_id == document.id
            )
        ).all()

        assert len(chunks) > 0
        assert all(chunk.page_number == 1 for chunk in chunks)

    finally:
        db.close()
        engine.dispose()


def test_store_pdf_rejects_duplicate_document(
    tmp_path, monkeypatch
):
    engine, db = create_test_database(tmp_path)
    storage_dir = configure_test_storage(monkeypatch, tmp_path)

    try:
        paper = create_test_paper(db)

        first_pdf = tmp_path / "first.pdf"
        second_pdf = tmp_path / "renamed-copy.pdf"

        create_test_pdf(first_pdf)
        second_pdf.write_bytes(first_pdf.read_bytes())

        store_pdf(db, paper.id, first_pdf)

        with pytest.raises(DuplicateDocumentError):
            store_pdf(db, paper.id, second_pdf)

        stored_files = list(storage_dir.glob("*.pdf"))

        assert len(stored_files) == 1

    finally:
        db.close()
        engine.dispose()


def test_store_pdf_rejects_missing_paper(
    tmp_path, monkeypatch
):
    engine, db = create_test_database(tmp_path)
    configure_test_storage(monkeypatch, tmp_path)

    try:
        pdf_path = tmp_path / "paper.pdf"
        create_test_pdf(pdf_path)

        with pytest.raises(ValueError, match="does not exist"):
            store_pdf(
                db=db,
                paper_id=999,
                file_path=pdf_path,
            )

    finally:
        db.close()
        engine.dispose()


def test_store_pdf_cleans_up_file_when_database_work_fails(
    tmp_path, monkeypatch
):
    engine, db = create_test_database(tmp_path)
    storage_dir = configure_test_storage(monkeypatch, tmp_path)

    try:
        paper = create_test_paper(db)

        pdf_path = tmp_path / "paper.pdf"
        create_test_pdf(pdf_path)

        def fail_chunking(*args, **kwargs):
            raise RuntimeError("Simulated chunking failure")

        monkeypatch.setattr(
            pdf_storage,
            "chunk_pages",
            fail_chunking,
        )

        with pytest.raises(RuntimeError, match="Simulated chunking failure"):
            store_pdf(db, paper.id, pdf_path)

        documents = db.scalars(
            select(PaperDocument)
        ).all()

        assert documents == []
        assert list(storage_dir.glob("*.pdf")) == []

    finally:
        db.close()
        engine.dispose()
