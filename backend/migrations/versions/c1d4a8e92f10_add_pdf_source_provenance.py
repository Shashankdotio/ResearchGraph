"""add PDF source provenance

Revision ID: c1d4a8e92f10
Revises: 7ac41e8d2f10
Create Date: 2026-12-27
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "c1d4a8e92f10"
down_revision: Union[str, Sequence[str], None] = "7ac41e8d2f10"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "paper_documents",
        sa.Column("source_url", sa.String(length=2000), nullable=True),
    )
    op.add_column(
        "paper_documents",
        sa.Column("downloaded_at", sa.DateTime(timezone=True), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("paper_documents", "downloaded_at")
    op.drop_column("paper_documents", "source_url")
