
from dataclasses import dataclass
from pathlib import Path

from app.extraction.pdf import ExtractedPDF, extract_pdf
from app.extraction.chunking import TextChunk, chunk_pages


@dataclass(frozen=True)
class ProcessedDocument:
    """Complete result of processing a research paper PDF."""

    document: ExtractedPDF
    chunks: list[TextChunk]


def process_pdf(
    file_path: str | Path,
    max_chars: int = 1200,
    overlap: int = 150,
) -> ProcessedDocument:
    """
    Extract and chunk a PDF while preserving page-level provenance.
    """
    extracted_document = extract_pdf(file_path)

    chunks = chunk_pages(
        pages=extracted_document.pages,
        max_chars=max_chars,
        overlap=overlap,
    )

    return ProcessedDocument(
        document=extracted_document,
        chunks=chunks,
    )
