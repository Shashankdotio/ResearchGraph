
from pydantic import BaseModel, Field


class OpenAlexIngestionRequest(BaseModel):
    """Request to import papers from OpenAlex."""

    query: str = Field(min_length=1, max_length=500)
    per_page: int = Field(default=10, ge=1, le=100)


class IngestionResponse(BaseModel):
    """Summary of a paper ingestion operation."""

    retrieved: int
    imported: int
    skipped: int
