
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


EvidenceCategory = Literal[
    "method",
    "dataset",
    "metric",
    "result",
    "limitation",
    "research_question",
]

ReviewStatus = Literal["pending", "accepted", "rejected"]


class EvidenceCandidate(BaseModel):
    """Evidence proposed by an LLM before source verification."""

    model_config = ConfigDict(extra="forbid")

    category: EvidenceCategory
    claim: str = Field(min_length=5, max_length=2000)
    source_quote: str = Field(min_length=5, max_length=2000)
    metadata: dict[str, Any] = Field(default_factory=dict)


class EvidenceCandidateResponse(BaseModel):
    """Structured response expected from the local LLM."""

    model_config = ConfigDict(extra="forbid")

    candidates: list[EvidenceCandidate] = Field(default_factory=list)


class EvidenceRecord(BaseModel):
    """A structured research fact grounded in a source passage."""

    model_config = ConfigDict(extra="forbid")

    category: EvidenceCategory
    claim: str = Field(min_length=5, max_length=2000)
    source_quote: str = Field(min_length=5, max_length=2000)
    paper_id: int = Field(gt=0)
    document_id: int = Field(gt=0)
    chunk_id: int = Field(gt=0)
    page_number: int = Field(gt=0)
    metadata: dict[str, Any] = Field(default_factory=dict)
    extraction_confidence: float | None = Field(
        default=None, ge=0.0, le=1.0
    )
    review_status: ReviewStatus = "pending"


class EvidenceExtractionResponse(BaseModel):
    """Collection of validated evidence from a research document."""

    model_config = ConfigDict(extra="forbid")

    paper_id: int = Field(gt=0)
    document_id: int = Field(gt=0)
    records: list[EvidenceRecord] = Field(default_factory=list)
