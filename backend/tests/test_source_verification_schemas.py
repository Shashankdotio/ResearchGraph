import pytest
from pydantic import ValidationError

from app.models.source_verification_schemas import PaperSourceReviewUpdate


def test_default_review_is_pending_and_has_no_permissions():
    review = PaperSourceReviewUpdate()

    assert review.source_status == "pending"
    assert review.rights_status == "pending"
    assert review.download_approved is False
    assert review.redistribution_approved is False


def test_verified_source_requires_publisher_url():
    with pytest.raises(ValidationError, match="publisher or repository URL"):
        PaperSourceReviewUpdate(
            source_status="verified",
            reviewed_by="reviewer",
        )


def test_approved_rights_requires_license_evidence():
    with pytest.raises(ValidationError, match="license name and evidence URL"):
        PaperSourceReviewUpdate(
            rights_status="approved",
            reviewed_by="reviewer",
        )


def test_download_requires_verified_source_and_approved_rights():
    with pytest.raises(ValidationError, match="verified source and approved rights"):
        PaperSourceReviewUpdate(
            download_approved=True,
            reviewed_by="reviewer",
        )


def test_redistribution_requires_download_approval():
    with pytest.raises(ValidationError, match="requires download approval"):
        PaperSourceReviewUpdate(
            redistribution_approved=True,
            reviewed_by="reviewer",
        )


def test_completed_decision_requires_reviewer():
    with pytest.raises(ValidationError, match="reviewer name is required"):
        PaperSourceReviewUpdate(
            source_status="failed",
        )


def test_valid_review_can_approve_download_without_redistribution():
    review = PaperSourceReviewUpdate(
        source_status="verified",
        publisher_url="https://publisher.example/article",
        verified_pdf_url="https://publisher.example/article.pdf",
        rights_status="approved",
        license_name="CC BY 4.0",
        license_url="https://creativecommons.org/licenses/by/4.0/",
        download_approved=True,
        reviewed_by="ResearchGraph reviewer",
    )

    assert review.download_approved is True
    assert review.redistribution_approved is False


def test_valid_review_can_approve_redistribution_after_download():
    review = PaperSourceReviewUpdate(
        source_status="verified",
        publisher_url="https://publisher.example/article",
        rights_status="approved",
        license_name="CC BY 4.0",
        license_url="https://creativecommons.org/licenses/by/4.0/",
        download_approved=True,
        redistribution_approved=True,
        reviewed_by="ResearchGraph reviewer",
    )

    assert review.redistribution_approved is True
