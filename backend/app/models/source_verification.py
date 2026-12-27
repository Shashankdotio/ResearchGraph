from datetime import datetime

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Integer,
    String,
    Text,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.database import Base


class PaperSourceReview(Base):
    """Current source-verification and rights-review state for one paper."""

    __tablename__ = "paper_source_reviews"

    __table_args__ = (
        CheckConstraint(
            "source_status IN ('pending', 'verified', 'failed')",
            name="ck_source_review_source_status",
        ),
        CheckConstraint(
            "rights_status IN ('pending', 'approved', 'restricted', 'needs_review')",
            name="ck_source_review_rights_status",
        ),
        CheckConstraint(
            "download_approved = false OR "
            "(source_status = 'verified' AND rights_status = 'approved')",
            name="ck_source_review_download_requires_approval",
        ),
        CheckConstraint(
            "redistribution_approved = false OR download_approved = true",
            name="ck_source_review_redistribution_requires_download",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    paper_id: Mapped[int] = mapped_column(
        ForeignKey("papers.id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
        index=True,
    )

    source_status: Mapped[str] = mapped_column(
        String(20), nullable=False, default="pending", server_default="pending"
    )
    publisher_url: Mapped[str | None] = mapped_column(String(2000))
    verified_pdf_url: Mapped[str | None] = mapped_column(String(2000))
    publication_version: Mapped[str | None] = mapped_column(String(100))
    source_evidence_notes: Mapped[str | None] = mapped_column(Text)

    rights_status: Mapped[str] = mapped_column(
        String(20), nullable=False, default="pending", server_default="pending"
    )
    license_name: Mapped[str | None] = mapped_column(String(200))
    license_url: Mapped[str | None] = mapped_column(String(2000))
    rights_evidence_notes: Mapped[str | None] = mapped_column(Text)

    download_approved: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default="false"
    )
    redistribution_approved: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default="false"
    )

    reviewed_by: Mapped[str | None] = mapped_column(String(200))
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    reviewer_notes: Mapped[str | None] = mapped_column(Text)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
