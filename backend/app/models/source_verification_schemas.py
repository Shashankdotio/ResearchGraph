from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, model_validator


SourceStatus = Literal["pending", "verified", "failed"]
RightsStatus = Literal["pending", "approved", "restricted", "needs_review"]


class PaperSourceReviewUpdate(BaseModel):
    """Complete replacement of the current source and rights review."""

    model_config = ConfigDict(extra="forbid")

    source_status: SourceStatus = "pending"
    publisher_url: HttpUrl | None = None
    verified_pdf_url: HttpUrl | None = None
    publication_version: str | None = Field(default=None, max_length=100)
    source_evidence_notes: str | None = None

    rights_status: RightsStatus = "pending"
    license_name: str | None = Field(default=None, max_length=200)
    license_url: HttpUrl | None = None
    rights_evidence_notes: str | None = None

    download_approved: bool = False
    redistribution_approved: bool = False

    reviewed_by: str | None = Field(default=None, max_length=200)
    reviewer_notes: str | None = None

    @model_validator(mode="after")
    def validate_review_decisions(self):
        if self.source_status == "verified" and self.publisher_url is None:
            raise ValueError("A verified source requires a publisher or repository URL.")

        if self.rights_status == "approved":
            if not self.license_name or not self.license_url:
                raise ValueError(
                    "An approved rights review requires the license name and evidence URL."
                )

        if self.download_approved and not (
            self.source_status == "verified" and self.rights_status == "approved"
        ):
            raise ValueError(
                "Download approval requires a verified source and approved rights review."
            )

        if self.redistribution_approved and not self.download_approved:
            raise ValueError(
                "Redistribution approval requires download approval."
            )

        if (
            self.source_status != "pending"
            or self.rights_status != "pending"
            or self.download_approved
            or self.redistribution_approved
        ) and not self.reviewed_by:
            raise ValueError("A reviewer name is required for a completed review decision.")

        return self


class PaperSourceReviewRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    paper_id: int
    source_status: SourceStatus
    publisher_url: str | None
    verified_pdf_url: str | None
    publication_version: str | None
    source_evidence_notes: str | None
    rights_status: RightsStatus
    license_name: str | None
    license_url: str | None
    rights_evidence_notes: str | None
    download_approved: bool
    redistribution_approved: bool
    reviewed_by: str | None
    reviewed_at: datetime | None
    reviewer_notes: str | None
    created_at: datetime
    updated_at: datetime
