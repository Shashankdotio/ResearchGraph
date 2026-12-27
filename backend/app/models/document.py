from pgvector.sqlalchemy import Vector
from datetime import datetime

from sqlalchemy import (
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.database import Base


class PaperDocument(Base):
    """A PDF document associated with a research paper."""

    __tablename__ = "paper_documents"

    __table_args__ = (
        UniqueConstraint(
            "paper_id",
            "sha256",
            name="uq_paper_document_hash",
        ),
    )

    id: Mapped[int] = mapped_column(
        Integer, primary_key=True, autoincrement=True
    )

    paper_id: Mapped[int] = mapped_column(
        ForeignKey("papers.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )

    original_filename: Mapped[str] = mapped_column(
        String(255), nullable=False
    )

    storage_path: Mapped[str] = mapped_column(
        String(2000), nullable=False
    )

    sha256: Mapped[str] = mapped_column(
        String(64), nullable=False
    )

    content_type: Mapped[str] = mapped_column(
        String(100), nullable=False, default="application/pdf"
    )

    file_size_bytes: Mapped[int] = mapped_column(
        Integer, nullable=False
    )

    page_count: Mapped[int] = mapped_column(
        Integer, nullable=False
    )

    source_url: Mapped[str | None] = mapped_column(
        String(2000), nullable=True
    )

    downloaded_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )


class PaperChunk(Base):
    """An extracted passage with its original PDF location."""

    __tablename__ = "paper_chunks"

    __table_args__ = (
        UniqueConstraint(
            "document_id",
            "chunk_index",
            name="uq_document_chunk_index",
        ),
        Index(
            "ix_paper_chunks_document_page",
            "document_id",
            "page_number",
        ),
    )

    id: Mapped[int] = mapped_column(
        Integer, primary_key=True, autoincrement=True
    )

    document_id: Mapped[int] = mapped_column(
        ForeignKey("paper_documents.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )

    chunk_index: Mapped[int] = mapped_column(
        Integer, nullable=False
    )

    page_number: Mapped[int] = mapped_column(
        Integer, nullable=False
    )

    text: Mapped[str] = mapped_column(
        Text, nullable=False
    )

    char_start: Mapped[int] = mapped_column(
        Integer, nullable=False
    )

    char_end: Mapped[int] = mapped_column(
        Integer, nullable=False
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    embedding: Mapped[list[float] | None] = mapped_column(
        Vector(384),
        nullable=True,
    )
