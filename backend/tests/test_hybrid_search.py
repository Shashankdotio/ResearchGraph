
from types import SimpleNamespace

import pytest

from app.services.hybrid_search import reciprocal_rank_fusion


def make_result(chunk_id):
    return SimpleNamespace(
        chunk_id=chunk_id,
        paper_id=3,
        paper_title="Attention Is All You Need",
        document_id=2,
        page_number=2,
        chunk_index=chunk_id,
        text=f"Research passage {chunk_id}",
    )


def test_rrf_rewards_results_found_by_both_methods():
    semantic = [
        make_result(1),
        make_result(2),
    ]

    keyword = [
        make_result(2),
        make_result(3),
    ]

    results = reciprocal_rank_fusion(
        semantic,
        keyword,
        limit=3,
    )

    assert results[0].chunk_id == 2
    assert results[0].semantic_rank == 2
    assert results[0].keyword_rank == 1


def test_rrf_preserves_individual_ranks():
    semantic = [make_result(1)]
    keyword = [make_result(2)]

    results = reciprocal_rank_fusion(
        semantic,
        keyword,
        limit=2,
    )

    by_id = {result.chunk_id: result for result in results}

    assert by_id[1].semantic_rank == 1
    assert by_id[1].keyword_rank is None
    assert by_id[2].semantic_rank is None
    assert by_id[2].keyword_rank == 1


def test_rrf_respects_result_limit():
    semantic = [make_result(i) for i in range(1, 6)]

    results = reciprocal_rank_fusion(
        semantic,
        [],
        limit=3,
    )

    assert len(results) == 3


def test_rrf_rejects_invalid_limit():
    with pytest.raises(ValueError, match="Search limit must be positive"):
        reciprocal_rank_fusion([], [], limit=0)


def test_rrf_rejects_invalid_constant():
    with pytest.raises(ValueError, match="RRF constant must be positive"):
        reciprocal_rank_fusion([], [], rrf_k=0)
