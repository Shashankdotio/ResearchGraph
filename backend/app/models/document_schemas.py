
from datetime import datetime

from pydantic import BaseModel, ConfigDict


class DocumentUploadResponse(BaseModel):
    """Public response after successfully storing a PDF."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    paper_id: int
    original_filename: str
    sha256: str
    file_size_bytes: int
    page_count: int
    chunk_count: int
    created_at: datetime
    source_url: str | None = None
    downloaded_at: datetime | None = None

class EmbeddingResponse(BaseModel):
    document_id: int
    chunks_embedded: int
    message: str