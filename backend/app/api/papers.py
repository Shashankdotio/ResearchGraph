
from collections.abc import Generator

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.models.database import PaperRecord
from app.models.paper import PaperCreate, PaperList, PaperRead

router = APIRouter(prefix="/papers", tags=["papers"])


def get_db(request: Request) -> Generator[Session, None, None]:
    """Provide a database session for each API request."""
    db = request.app.state.session_factory()

    try:
        yield db
    finally:
        db.close()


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
