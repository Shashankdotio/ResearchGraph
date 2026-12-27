
import pytest
from pydantic import ValidationError

from app.extraction.schemas import (
    EvidenceRecord,
    EvidenceExtractionResponse,
)


def test_valid_evidence_record():
    record = EvidenceRecord(
        category="metric",
        claim="The proposed model achieved an F1-score of 92.96.",
        source_quote="The model achieved an F1-score equal to 92.96.",
        paper_id=10,
        document_id=3,
        chunk_id=46,
        page_number=1,
        metadata={"metric_name": "F1-score", "value": 92.96},
    )

    assert record.category == "metric"
    assert record.review_status == "pending"
    assert record.paper_id == 10


def test_invalid_category_is_rejected():
    with pytest.raises(ValidationError):
        EvidenceRecord(
            category="prediction",
            claim="An example research claim.",
            source_quote="Supporting source text.",
            paper_id=10,
            document_id=3,
            chunk_id=46,
            page_number=1,
        )


def test_confidence_must_be_between_zero_and_one():
    with pytest.raises(ValidationError):
        EvidenceRecord(
            category="result",
            claim="An example research result.",
            source_quote="Supporting source text.",
            paper_id=10,
            document_id=3,
            chunk_id=46,
            page_number=1,
            extraction_confidence=1.5,
        )


def test_extraction_response():
    response = EvidenceExtractionResponse(
        paper_id=10,
        document_id=3,
        records=[],
    )

    assert response.paper_id == 10
    assert response.records == []
