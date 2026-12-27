from dataclasses import dataclass, replace
from typing import Literal

from app.services.license_review import LicenseAssessment


RightsStatus = Literal["pending", "approved", "rejected"]


@dataclass(frozen=True)
class CorpusManifestEntry:
    paper_id: str
    title: str
    source: str
    pdf_url: str | None
    landing_page_url: str | None
    license: LicenseAssessment

    rights_review_status: RightsStatus = "pending"
    download_approved: bool = False
    redistribution_approved: bool = False

    reviewer: str | None = None
    review_notes: str | None = None

    def __post_init__(self):
        if not self.paper_id.strip():
            raise ValueError("paper_id cannot be empty.")

        if not self.title.strip():
            raise ValueError("title cannot be empty.")

        if not self.source.strip():
            raise ValueError("source cannot be empty.")

        if self.rights_review_status not in {
            "pending", "approved", "rejected"
        }:
            raise ValueError("Invalid rights review status.")

        if self.rights_review_status != "approved":
            if self.download_approved or self.redistribution_approved:
                raise ValueError(
                    "Permissions require approved rights review."
                )

        if self.redistribution_approved and not self.download_approved:
            raise ValueError(
                "Redistribution approval requires download approval."
            )

        if self.rights_review_status == "approved" and not self.reviewer:
            raise ValueError(
                "An approved entry must identify its reviewer."
            )

    def review_rights(
        self,
        reviewer: str,
        status: Literal["approved", "rejected"],
        notes: str,
        download_approved: bool = False,
        redistribution_approved: bool = False,
    ):
        if not reviewer.strip():
            raise ValueError("Reviewer cannot be empty.")

        if status not in {"approved", "rejected"}:
            raise ValueError("Review status must be approved or rejected.")

        if status == "rejected" and (
            download_approved or redistribution_approved
        ):
            raise ValueError("Rejected entries cannot have permissions.")

        return replace(
            self,
            rights_review_status=status,
            reviewer=reviewer,
            review_notes=notes,
            download_approved=download_approved,
            redistribution_approved=redistribution_approved,
        )