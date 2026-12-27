
from dataclasses import dataclass

from app.extraction.pdf import ExtractedPage


@dataclass(frozen=True)
class TextChunk:
    """A searchable text passage linked to its original PDF page."""

    chunk_index: int
    page_number: int
    text: str
    char_start: int
    char_end: int


def chunk_pages(
    pages: list[ExtractedPage],
    max_chars: int = 1200,
    overlap: int = 150,
) -> list[TextChunk]:
    """
    Split extracted PDF pages into overlapping, page-aware chunks.

    Character offsets refer to the original page text.
    """
    if max_chars <= 0:
        raise ValueError("max_chars must be greater than zero.")

    if overlap < 0 or overlap >= max_chars:
        raise ValueError("overlap must be non-negative and smaller than max_chars.")

    chunks = []
    chunk_index = 0

    for page in pages:
        text = page.text

        if not text.strip():
            continue

        start = 0

        while start < len(text):
            end = min(start + max_chars, len(text))

            # Prefer splitting at a word boundary.
            if end < len(text):
                boundary = text.rfind(" ", start, end)
                if boundary > start:
                    end = boundary

            chunk_text = text[start:end].strip()

            if chunk_text:
                chunks.append(
                    TextChunk(
                        chunk_index=chunk_index,
                        page_number=page.page_number,
                        text=chunk_text,
                        char_start=start,
                        char_end=end,
                    )
                )
                chunk_index += 1

            if end >= len(text):
                break

            start = max(start + 1, end - overlap)

    return chunks
