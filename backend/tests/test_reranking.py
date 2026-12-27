
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from app.services.reranking import rerank_results


def make_result(chunk_id, text):
    return SimpleNamespace(
        chunk_id=chunk_id,
        paper_id=3,
        paper_title="Attention Is All You Need",
        document_id=2,
        page_number=chunk_id,
        chunk_index=chunk_id,
        text=text,
        rrf_score=0.03,
        semantic_rank=1,
        keyword_rank=2,
    )


def test_reranking_orders_results_by_model_score():
    results = [
        make_result(1, "A table about computational complexity."),
        make_result(2, "Positional encoding uses sine and cosine functions."),
        make_result(3, "A discussion of attention heads."),
    ]

    mock_model = MagicMock()
    mock_model.predict.return_value = [0.2, 0.9, 0.4]

    with patch(
        "app.services.reranking.get_reranker",
        return_value=mock_model,
    ):
        ranked = rerank_results(
            "How does positional encoding work?",
            results,
            limit=3,
        )

    assert [item.chunk_id for item in ranked] == [2, 3, 1]
    assert ranked[0].reranker_score == pytest.approx(0.9)


def test_reranking_respects_result_limit():
    results = [
        make_result(1, "Passage one."),
        make_result(2, "Passage two."),
        make_result(3, "Passage three."),
    ]

    mock_model = MagicMock()
    mock_model.predict.return_value = [0.2, 0.9, 0.4]

    with patch(
        "app.services.reranking.get_reranker",
        return_value=mock_model,
    ):
        ranked = rerank_results(
            "Research question",
            results,
            limit=2,
        )

    assert len(ranked) == 2
    assert ranked[0].chunk_id == 2


def test_reranking_handles_empty_results():
    with patch("app.services.reranking.get_reranker") as mock_loader:
        ranked = rerank_results("Research question", [])

    assert ranked == []
    mock_loader.assert_not_called()


def test_reranking_rejects_empty_query():
    with pytest.raises(ValueError, match="Search query cannot be empty"):
        rerank_results("   ", [])


def test_reranking_rejects_invalid_limit():
    with pytest.raises(ValueError, match="Search limit must be positive"):
        rerank_results("Research question", [], limit=0)
