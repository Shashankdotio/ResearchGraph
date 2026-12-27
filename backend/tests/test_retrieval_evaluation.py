
import pytest

from app.services.retrieval_evaluation import (
    recall_at_k,
    reciprocal_rank,
    ndcg_at_k,
)


def test_recall_at_k():
    assert recall_at_k([1, 2, 3, 4, 5], [2, 3, 8]) == pytest.approx(2 / 3)


def test_recall_at_k_no_relevant_results():
    assert recall_at_k([1, 2, 3], [8, 9]) == 0.0


def test_recall_at_k_empty_relevant_list():
    assert recall_at_k([1, 2, 3], []) == 0.0


def test_reciprocal_rank():
    assert reciprocal_rank([1, 2, 3], [3]) == pytest.approx(1 / 3)


def test_reciprocal_rank_no_match():
    assert reciprocal_rank([1, 2, 3], [8]) == 0.0


def test_ndcg_at_k_perfect_ranking():
    assert ndcg_at_k([1, 2, 3], [1, 2, 3]) == pytest.approx(1.0)


def test_ndcg_at_k_reversed_ranking():
    # Relevant chunks are ranked below irrelevant chunks.
    score = ndcg_at_k([8, 9, 1, 2], [1, 2])
    assert score < 1.0


def test_ndcg_at_k_empty_relevant_list():
    assert ndcg_at_k([1, 2, 3], []) == 0.0
