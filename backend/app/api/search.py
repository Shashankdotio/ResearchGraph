
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.api.dependencies import get_db
from app.models.search import (
    SemanticSearchRequest,
    SemanticSearchResponse,
    SearchResultItem,
)
from app.services.semantic_search import search_similar_chunks


router = APIRouter(prefix="/search", tags=["search"])


@router.post(
    "/semantic",
    response_model=SemanticSearchResponse,
)
def semantic_search(
    payload: SemanticSearchRequest,
    db: Session = Depends(get_db),
) -> SemanticSearchResponse:
    """Retrieve research passages using semantic similarity."""

    try:
        results = search_similar_chunks(
            db=db,
            query=payload.query,
            limit=payload.limit,
        )

        result_items = [
            SearchResultItem(
                chunk_id=result.chunk_id,
                paper_id=result.paper_id,
                paper_title=result.paper_title,
                document_id=result.document_id,
                page_number=result.page_number,
                chunk_index=result.chunk_index,
                text=result.text,
                cosine_distance=result.cosine_distance,
                similarity_score=max(
                    0.0,
                    min(1.0, 1.0 - result.cosine_distance),
                ),
            )
            for result in results
        ]

        return SemanticSearchResponse(
            query=payload.query,
            total=len(result_items),
            results=result_items,
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Semantic search failed.",
        ) from exc
