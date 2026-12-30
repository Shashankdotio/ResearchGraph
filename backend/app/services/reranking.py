
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING

from app.services.hybrid_search import HybridSearchResult

if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder


MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


@dataclass(frozen=True)
class RerankedSearchResult:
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
    reranker_score: float


@lru_cache(maxsize=1)
def get_reranker() -> "CrossEncoder":
    """Load and cache the local CrossEncoder model."""
    import torch
    from sentence_transformers import CrossEncoder

    device = "mps" if torch.backends.mps.is_available() else "cpu"

    return CrossEncoder(
        MODEL_NAME,
        device=device,
    )


def rerank_results(
    query: str,
    results: list[HybridSearchResult],
    limit: int = 5,
) -> list[RerankedSearchResult]:
    """Rerank hybrid retrieval candidates using a CrossEncoder."""

    if not query or not query.strip():
        raise ValueError("Search query cannot be empty.")

    if limit <= 0:
        raise ValueError("Search limit must be positive.")

    if not results:
        return []

    model = get_reranker()

    pairs = [
        (query.strip(), result.text)
        for result in results
    ]

    scores = model.predict(pairs)

    ranked = sorted(
        zip(results, scores, strict=True),
        key=lambda item: float(item[1]),
        reverse=True,
    )

    return [
        RerankedSearchResult(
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
            reranker_score=float(score),
        )
        for result, score in ranked[:limit]
    ]
