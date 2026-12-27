
from dataclasses import dataclass
from pathlib import Path

import pymupdf


@dataclass(frozen=True)
class ExtractedPage:
    """Text extracted from one PDF page."""

    page_number: int
    text: str


@dataclass(frozen=True)
class ExtractedPDF:
    """Metadata and extracted content from a PDF."""

    filename: str
    page_count: int
    pages: list[ExtractedPage]


def extract_pdf(file_path: str | Path) -> ExtractedPDF:
    """
    Extract text from a PDF while preserving page numbers.

    Args:
        file_path: Path to the PDF file.

    Returns:
        ExtractedPDF containing metadata and page-level text.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file is invalid or cannot be read as a PDF.
    """
    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(f"PDF file not found: {path}")

    try:
        with pymupdf.open(path) as document:
            if document.is_encrypted:
                raise ValueError("Encrypted PDFs are not supported.")

            pages = []

            for index, page in enumerate(document):
                text = page.get_text("text").strip()

                pages.append(
                    ExtractedPage(
                        page_number=index + 1,
                        text=text,
                    )
                )

            return ExtractedPDF(
                filename=path.name,
                page_count=len(document),
                pages=pages,
            )

    except (pymupdf.FileDataError, RuntimeError) as exc:
        raise ValueError("The provided file is not a readable PDF.") from exc
