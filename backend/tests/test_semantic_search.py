
import pytest
from unittest.mock import Mock

from app.services import semantic_search


def test_search_rejects_empty_query():
    with pytest.raises(
        ValueError,
        match="Search query cannot be empty",
    ):
        semantic_search.search_similar_chunks(
            db=None,
            query="   ",
        )


@pytest.mark.parametrize("limit", [0, -1])
def test_search_rejects_invalid_limit(limit):
    with pytest.raises(
        ValueError,
        match="Search limit must be positive",
    ):
        semantic_search.search_similar_chunks(
            db=None,
            query="transformer architecture",
            limit=limit,
        )


def test_search_generates_query_embedding(monkeypatch):
    db = Mock()
    db.execute.return_value.all.return_value = []

    called = {}

    def fake_embedding(query):
        called["query"] = query
        return [0.1] * 384

    monkeypatch.setattr(
        semantic_search,
        "generate_query_embedding",
        fake_embedding,
    )

    results = semantic_search.search_similar_chunks(
        db=db,
        query="How do transformers process sequences?",
    )

    assert called["query"] == "How do transformers process sequences?"
    assert results == []
    db.execute.assert_called_once()


def test_search_returns_paper_provenance(monkeypatch):
    db = Mock()

    db.execute.return_value.all.return_value = [
        (
            10,
            5,
            "Attention Is All You Need",
            3,
            2,
            0,
            "Transformers use attention mechanisms.",
            0.12,
        )
    ]

    monkeypatch.setattr(
        semantic_search,
        "generate_query_embedding",
        lambda query: [0.1] * 384,
    )

    results = semantic_search.search_similar_chunks(
        db=db,
        query="Explain transformer attention.",
    )

    assert len(results) == 1

    result = results[0]

    assert result.chunk_id == 10
    assert result.paper_id == 5
    assert result.paper_title == "Attention Is All You Need"
    assert result.document_id == 3
    assert result.page_number == 2
    assert result.chunk_index == 0
    assert result.text == "Transformers use attention mechanisms."
    assert result.cosine_distance == pytest.approx(0.12)
