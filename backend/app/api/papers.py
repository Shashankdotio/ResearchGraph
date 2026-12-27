import logging
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.api.dependencies import get_db
from app.config import PROJECT_ROOT
from app.models.database import PaperRecord
from app.models.document import PaperDocument
from app.models.source_verification import PaperSourceReview
from app.models.paper import PaperCreate, PaperList, PaperRead

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/papers", tags=["papers"])


def serialize_paper(paper: PaperRecord) -> PaperRead:
    """Convert a SQLAlchemy record into the public API schema."""
    return PaperRead(
        id=paper.id,
        source_id=paper.source_id,
        title=paper.title,
        abstract=paper.abstract,
        authors=paper.authors,
        publication_year=paper.publication_year,
        doi=paper.doi,
        venue=paper.venue,
        source_url=paper.source_url,
        created_at=paper.created_at.isoformat(),
    )


@router.post(
    "",
    response_model=PaperRead,
    status_code=status.HTTP_201_CREATED,
)
def create_paper(
    payload: PaperCreate,
    db: Session = Depends(get_db),
) -> PaperRead:
    """Add a research paper to the catalog."""

    paper = PaperRecord(
        source_id=payload.source_id,
        title=payload.title,
        abstract=payload.abstract,
        authors=payload.authors,
        publication_year=payload.publication_year,
        doi=payload.doi,
        venue=payload.venue,
        source_url=payload.source_url,
    )

    db.add(paper)

    try:
        db.flush()
        # Every catalog paper receives a pending source-review ledger row.
        db.add(PaperSourceReview(paper_id=paper.id))
        db.commit()
        db.refresh(paper)
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="A paper with this source_id already exists.",
        ) from exc

    return serialize_paper(paper)


@router.get("", response_model=PaperList)
def list_papers(
    db: Session = Depends(get_db),
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> PaperList:
    """Return papers with pagination."""

    total = db.scalar(
        select(func.count()).select_from(PaperRecord)
    ) or 0

    statement = (
        select(PaperRecord)
        .order_by(PaperRecord.id)
        .limit(limit)
        .offset(offset)
    )

    papers = db.scalars(statement).all()

    return PaperList(
        items=[serialize_paper(paper) for paper in papers],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get("/{paper_id}", response_model=PaperRead)
def get_paper(
    paper_id: int,
    db: Session = Depends(get_db),
) -> PaperRead:
    """Fetch a paper by its internal catalog ID."""

    paper = db.get(PaperRecord, paper_id)

    if paper is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Paper not found.",
        )

    return serialize_paper(paper)

@router.delete(
    "/{paper_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
def delete_paper(
    paper_id: int,
    db: Session = Depends(get_db),
) -> Response:
    """Delete a paper and its associated documents."""

    paper = db.get(PaperRecord, paper_id)

    if paper is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Paper not found.",
        )

    # Collect associated PDF paths before deleting database records.
    documents = db.scalars(
        select(PaperDocument).where(
            PaperDocument.paper_id == paper_id
        )
    ).all()

    pdf_paths = [
        PROJECT_ROOT / document.storage_path
        for document in documents
    ]

    # PostgreSQL foreign-key cascades delete documents and chunks.
    db.delete(paper)
    db.commit()

    # Remove physical PDF files after the database transaction succeeds.
    storage_root = (
        PROJECT_ROOT / "backend" / "storage" / "papers"
    ).resolve()

    for pdf_path in pdf_paths:
        try:
            resolved_path = pdf_path.resolve()

            # Only delete files inside ResearchGraph's PDF storage folder.
            if resolved_path.is_relative_to(storage_root):
                resolved_path.unlink(missing_ok=True)

        except OSError:
            logger.exception(
                "Could not remove PDF file: %s",
                pdf_path,
            )

    return Response(status_code=status.HTTP_204_NO_CONTENT)
