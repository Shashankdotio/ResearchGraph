
from dataclasses import dataclass

from sqlalchemy.orm import Session

from app.services.keyword_search import search_keyword_chunks
from app.services.semantic_search import search_similar_chunks


@dataclass(frozen=True)
class HybridSearchResult:
    chunk_id: int
    paper_id: int
    paper_title: str
    document_id: int
    page_number: int
    chunk_index: int
    text: str
    rrf_score: float
    semantic_rank: int | None
    keyword_rank: int | None


def reciprocal_rank_fusion(
    semantic_results,
    keyword_results,
    limit: int = 5,
    rrf_k: int = 60,
) -> list[HybridSearchResult]:
    """Combine semantic and keyword rankings using RRF."""

    if limit <= 0:
        raise ValueError("Search limit must be positive.")

    if rrf_k <= 0:
        raise ValueError("RRF constant must be positive.")

    fused = {}

    for rank, result in enumerate(semantic_results, start=1):
        chunk_id = result.chunk_id

        if chunk_id not in fused:
            fused[chunk_id] = {
                "result": result,
                "rrf_score": 0.0,
                "semantic_rank": None,
                "keyword_rank": None,
            }

        fused[chunk_id]["rrf_score"] += 1 / (rrf_k + rank)
        fused[chunk_id]["semantic_rank"] = rank

    for rank, result in enumerate(keyword_results, start=1):
        chunk_id = result.chunk_id

        if chunk_id not in fused:
            fused[chunk_id] = {
                "result": result,
                "rrf_score": 0.0,
                "semantic_rank": None,
                "keyword_rank": None,
            }

        fused[chunk_id]["rrf_score"] += 1 / (rrf_k + rank)
        fused[chunk_id]["keyword_rank"] = rank

    ranked = sorted(
        fused.values(),
        key=lambda item: item["rrf_score"],
        reverse=True,
    )

    results = []

    for item in ranked[:limit]:
        result = item["result"]

        results.append(
            HybridSearchResult(
                chunk_id=result.chunk_id,
                paper_id=result.paper_id,
                paper_title=result.paper_title,
                document_id=result.document_id,
                page_number=result.page_number,
                chunk_index=result.chunk_index,
                text=result.text,
                rrf_score=item["rrf_score"],
                semantic_rank=item["semantic_rank"],
                keyword_rank=item["keyword_rank"],
            )
        )

    return results


def search_hybrid_chunks(
    db: Session,
    query: str,
    limit: int = 5,
    candidate_limit: int = 20,
) -> list[HybridSearchResult]:
    """Retrieve candidates using both methods and fuse their rankings."""

    if not query or not query.strip():
        raise ValueError("Search query cannot be empty.")

    if limit <= 0 or candidate_limit <= 0:
        raise ValueError("Search limits must be positive.")

    semantic_results = search_similar_chunks(
        db,
        query,
        limit=candidate_limit,
    )

    keyword_results = search_keyword_chunks(
        db,
        query,
        limit=candidate_limit,
    )

    return reciprocal_rank_fusion(
        semantic_results,
        keyword_results,
        limit=limit,
    )
