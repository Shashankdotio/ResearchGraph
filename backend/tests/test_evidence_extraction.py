from unittest.mock import MagicMock

import pytest

from app.models.document import PaperChunk
from app.services.evidence_extraction import (
    EvidenceValidationError,
    extract_evidence_from_chunk,
)


@pytest.fixture
def mock_db():
    db = MagicMock()

    db.scalar.return_value = PaperChunk(
        id=46,
        document_id=3,
        chunk_index=5,
        page_number=2,
        text=(
            "The proposed model achieved an F1-score of 92.96 "
            "on the evaluation dataset."
        ),
        char_start=0,
        char_end=85,
    )

    return db


def test_valid_evidence_is_created(mock_db):
    record = extract_evidence_from_chunk(
        mock_db,
        paper_id=10,
        document_id=3,
        chunk_id=46,
        category="metric",
        claim="The proposed model achieved an F1-score of 92.96.",
        source_quote="The proposed model achieved an F1-score of 92.96",
        metadata={"metric_name": "F1-score", "value": 92.96},
        extraction_confidence=0.9,
    )

    assert record.category == "metric"
    assert record.paper_id == 10
    assert record.document_id == 3
    assert record.chunk_id == 46
    assert record.page_number == 2
    assert record.review_status == "pending"


def test_unverified_quote_is_rejected(mock_db):
    with pytest.raises(
        EvidenceValidationError,
        match="source quote could not be verified",
    ):
        extract_evidence_from_chunk(
            mock_db,
            paper_id=10,
            document_id=3,
            chunk_id=46,
            category="result",
            claim="The model achieved 99% accuracy.",
            source_quote="The model achieved 99% accuracy.",
        )


def test_missing_chunk_is_rejected(mock_db):
    mock_db.scalar.return_value = None

    with pytest.raises(
        EvidenceValidationError,
        match="does not belong",
    ):
        extract_evidence_from_chunk(
            mock_db,
            paper_id=10,
            document_id=3,
            chunk_id=999,
            category="result",
            claim="An example research result.",
            source_quote="A source quote that cannot be verified.",
        )


def test_empty_claim_is_rejected(mock_db):
    with pytest.raises(
        EvidenceValidationError,
        match="Claim cannot be empty",
    ):
        extract_evidence_from_chunk(
            mock_db,
            paper_id=10,
            document_id=3,
            chunk_id=46,
            category="result",
            claim=" ",
            source_quote="The proposed model achieved an F1-score of 92.96",
        )


def test_invalid_category_is_rejected_by_schema(mock_db):
    with pytest.raises(ValueError):
        extract_evidence_from_chunk(
            mock_db,
            paper_id=10,
            document_id=3,
            chunk_id=46,
            category="prediction",
            claim="An example research claim.",
            source_quote="The proposed model achieved an F1-score of 92.96",
        )
