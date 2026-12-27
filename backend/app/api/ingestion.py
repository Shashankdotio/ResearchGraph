
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.api.dependencies import get_db
from app.models.ingestion import (
    IngestionResponse,
    OpenAlexIngestionRequest,
)
from app.services.ingestion import ingest_openalex_papers

router = APIRouter(prefix="/ingestion", tags=["ingestion"])


@router.post(
    "/openalex",
    response_model=IngestionResponse,
    status_code=status.HTTP_200_OK,
)
def import_from_openalex(
    payload: OpenAlexIngestionRequest,
    db: Session = Depends(get_db),
) -> IngestionResponse:
    """Search OpenAlex and import new papers into the catalog."""

    try:
        result = ingest_openalex_papers(
            db=db,
            query=payload.query,
            per_page=payload.per_page,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc

    return IngestionResponse(
        retrieved=result.retrieved,
        imported=result.imported,
        skipped=result.skipped,
    )
