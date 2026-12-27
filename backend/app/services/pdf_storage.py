import hashlib
import shutil
import uuid
from datetime import datetime
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import PROJECT_ROOT
from app.extraction.chunking import chunk_pages
from app.extraction.pdf import extract_pdf
from app.models.database import PaperRecord
from app.models.document import PaperDocument, PaperChunk


STORAGE_DIR = PROJECT_ROOT / "backend" / "storage" / "papers"


class DuplicateDocumentError(Exception):
    """Raised when the same PDF is already attached to a paper."""


def calculate_sha256(file_path: Path) -> str:
    """Calculate a file's SHA-256 hash without loading it all into memory."""
    digest = hashlib.sha256()

    with file_path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def store_pdf(
    db: Session,
    paper_id: int,
    file_path: str | Path,
    original_filename: str | None = None,
    source_url: str | None = None,
    downloaded_at: datetime | None = None,
) -> PaperDocument:
    """Store a PDF, provenance metadata, and extracted page-aware chunks."""

    source_path = Path(file_path)

    if not source_path.is_file():
        raise FileNotFoundError(f"PDF not found: {source_path}")

    if source_path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported.")

    paper = db.get(PaperRecord, paper_id)
    if paper is None:
        raise ValueError(f"Paper with ID {paper_id} does not exist.")

    extracted = extract_pdf(source_path)
    file_hash = calculate_sha256(source_path)

    existing = db.scalar(
        select(PaperDocument).where(
            PaperDocument.paper_id == paper_id,
            PaperDocument.sha256 == file_hash,
        )
    )

    if existing is not None:
        raise DuplicateDocumentError(
            "This PDF is already attached to the paper."
        )

    STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    stored_filename = f"{uuid.uuid4().hex}.pdf"
    destination = STORAGE_DIR / stored_filename

    document = PaperDocument(
        paper_id=paper_id,
        original_filename=(original_filename or source_path.name)[:255],
        storage_path=str(destination.relative_to(PROJECT_ROOT)),
        sha256=file_hash,
        content_type="application/pdf",
        file_size_bytes=source_path.stat().st_size,
        page_count=extracted.page_count,
        source_url=source_url,
        downloaded_at=downloaded_at,
    )

    file_saved = False

    try:
        shutil.copy2(source_path, destination)
        file_saved = True
        db.add(document)
        db.flush()

        for chunk in chunk_pages(extracted.pages):
            db.add(
                PaperChunk(
                    document_id=document.id,
                    chunk_index=chunk.chunk_index,
                    page_number=chunk.page_number,
                    text=chunk.text,
                    char_start=chunk.char_start,
                    char_end=chunk.char_end,
                )
            )

        db.commit()
        db.refresh(document)
        return document

    except Exception:
        db.rollback()
        if file_saved:
            destination.unlink(missing_ok=True)
        raise
