"""add paper source reviews

Revision ID: 7ac41e8d2f10
Revises: 203c4752f315
Create Date: 2026-12-27

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "7ac41e8d2f10"
down_revision: Union[str, Sequence[str], None] = "203c4752f315"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "paper_source_reviews",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("paper_id", sa.Integer(), nullable=False),
        sa.Column("source_status", sa.String(length=20), server_default="pending", nullable=False),
        sa.Column("publisher_url", sa.String(length=2000), nullable=True),
        sa.Column("verified_pdf_url", sa.String(length=2000), nullable=True),
        sa.Column("publication_version", sa.String(length=100), nullable=True),
        sa.Column("source_evidence_notes", sa.Text(), nullable=True),
        sa.Column("rights_status", sa.String(length=20), server_default="pending", nullable=False),
        sa.Column("license_name", sa.String(length=200), nullable=True),
        sa.Column("license_url", sa.String(length=2000), nullable=True),
        sa.Column("rights_evidence_notes", sa.Text(), nullable=True),
        sa.Column("download_approved", sa.Boolean(), server_default=sa.false(), nullable=False),
        sa.Column("redistribution_approved", sa.Boolean(), server_default=sa.false(), nullable=False),
        sa.Column("reviewed_by", sa.String(length=200), nullable=True),
        sa.Column("reviewed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("reviewer_notes", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.CheckConstraint(
            "source_status IN ('pending', 'verified', 'failed')",
            name="ck_source_review_source_status",
        ),
        sa.CheckConstraint(
            "rights_status IN ('pending', 'approved', 'restricted', 'needs_review')",
            name="ck_source_review_rights_status",
        ),
        sa.CheckConstraint(
            "download_approved = false OR "
            "(source_status = 'verified' AND rights_status = 'approved')",
            name="ck_source_review_download_requires_approval",
        ),
        sa.CheckConstraint(
            "redistribution_approved = false OR download_approved = true",
            name="ck_source_review_redistribution_requires_download",
        ),
        sa.ForeignKeyConstraint(["paper_id"], ["papers.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("paper_id", name="uq_paper_source_reviews_paper_id"),
    )
    op.create_index(
        "ix_paper_source_reviews_paper_id",
        "paper_source_reviews",
        ["paper_id"],
        unique=True,
    )

    # Backfill one pending review row for every paper already in the catalog.
    op.execute(
        """
        INSERT INTO paper_source_reviews (paper_id)
        SELECT id FROM papers
        """
    )


def downgrade() -> None:
    op.drop_index("ix_paper_source_reviews_paper_id", table_name="paper_source_reviews")
    op.drop_table("paper_source_reviews")
