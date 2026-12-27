
import re
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.document import PaperChunk, PaperDocument
from app.extraction.schemas import EvidenceRecord


class EvidenceValidationError(ValueError):
    """Raised when proposed evidence cannot be verified against its source."""


def _normalize_text(text: str) -> str:
    """Normalize whitespace for robust source quote matching."""
    return re.sub(r"\s+", " ", text).strip()


def extract_evidence_from_chunk(
    db: Session,
    *,
    paper_id: int,
    document_id: int,
    chunk_id: int,
    category: str,
    claim: str,
    source_quote: str,
    metadata: dict[str, Any] | None = None,
    extraction_confidence: float | None = None,
) -> EvidenceRecord:
    """Validate proposed evidence against its original database chunk."""

    if not claim or not claim.strip():
        raise EvidenceValidationError("Claim cannot be empty.")

    if not source_quote or not source_quote.strip():
        raise EvidenceValidationError("Source quote cannot be empty.")

    statement = (
        select(PaperChunk)
        .join(
            PaperDocument,
            PaperChunk.document_id == PaperDocument.id,
        )
        .where(
            PaperChunk.id == chunk_id,
            PaperChunk.document_id == document_id,
            PaperDocument.paper_id == paper_id,
        )
    )

    chunk = db.scalar(statement)

    if chunk is None:
        raise EvidenceValidationError(
            "The requested chunk does not belong to the specified paper and document."
        )

    if _normalize_text(source_quote) not in _normalize_text(chunk.text):
        raise EvidenceValidationError(
            "The source quote could not be verified against the original chunk."
        )

    return EvidenceRecord(
        category=category,
        claim=claim.strip(),
        source_quote=source_quote.strip(),
        paper_id=paper_id,
        document_id=document_id,
        chunk_id=chunk.id,
        page_number=chunk.page_number,
        metadata=metadata or {},
        extraction_confidence=extraction_confidence,
        review_status="pending",
    )
