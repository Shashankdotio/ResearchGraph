from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.dependencies import get_db
from app.models.database import PaperRecord
from app.models.source_verification import PaperSourceReview
from app.models.source_verification_schemas import (
    PaperSourceReviewRead,
    PaperSourceReviewUpdate,
)

router = APIRouter(prefix="/papers", tags=["source verification"])


@router.get(
    "/{paper_id}/source-review",
    response_model=PaperSourceReviewRead,
)
def get_source_review(
    paper_id: int,
    db: Session = Depends(get_db),
) -> PaperSourceReviewRead:
    """Return the current source and rights review for a paper."""

    review = db.scalar(
        select(PaperSourceReview).where(PaperSourceReview.paper_id == paper_id)
    )
    if review is None:
        if db.get(PaperRecord, paper_id) is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Paper not found.",
            )
        # A missing row indicates an incomplete migration or inconsistent write.
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Source review record is missing. Run database migrations.",
        )

    return PaperSourceReviewRead.model_validate(review)


@router.put(
    "/{paper_id}/source-review",
    response_model=PaperSourceReviewRead,
)
def update_source_review(
    paper_id: int,
    payload: PaperSourceReviewUpdate,
    db: Session = Depends(get_db),
) -> PaperSourceReviewRead:
    """Replace the current review decision while enforcing conservative defaults."""

    paper = db.get(PaperRecord, paper_id)
    if paper is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Paper not found.",
        )

    review = db.scalar(
        select(PaperSourceReview).where(PaperSourceReview.paper_id == paper_id)
    )
    now = datetime.now(timezone.utc)

    if review is None:
        review = PaperSourceReview(paper_id=paper_id)
        db.add(review)

    values = payload.model_dump(mode="json")
    values["reviewed_at"] = (
        now if payload.reviewed_by is not None else None
    )
    values["updated_at"] = now

    for field, value in values.items():
        setattr(review, field, value)

    db.commit()
    db.refresh(review)
    return PaperSourceReviewRead.model_validate(review)
