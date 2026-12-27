
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.api.dependencies import get_db
from app.models.search import (
    SemanticSearchRequest,
    SemanticSearchResponse,
    SearchResultItem,
)
from app.services.semantic_search import search_similar_chunks

from app.models.search import (
    HybridSearchRequest,
    HybridSearchResponse,
    HybridSearchResultItem,
)
from app.services.hybrid_search import search_hybrid_chunks
from app.services.reranking import rerank_results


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


@router.post("/hybrid", response_model=HybridSearchResponse)
def hybrid_search(
    request: HybridSearchRequest,
    db: Session = Depends(get_db),
):
    try:
        candidates = search_hybrid_chunks(
            db=db,
            query=request.query,
            limit=request.candidate_limit,
            candidate_limit=request.candidate_limit,
        )

        reranked = rerank_results(
            query=request.query,
            results=candidates,
            limit=request.limit,
        )

        return HybridSearchResponse(
            query=request.query,
            total=len(reranked),
            results=[
                HybridSearchResultItem(
                    chunk_id=result.chunk_id,
                    paper_id=result.paper_id,
                    paper_title=result.paper_title,
                    document_id=result.document_id,
                    page_number=result.page_number,
                    chunk_index=result.chunk_index,
                    text=result.text,
                    rrf_score=result.rrf_score,
                    semantic_rank=result.semantic_rank,
                    keyword_rank=result.keyword_rank,
                    reranker_score=result.reranker_score,
                )
                for result in reranked
            ],
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc
