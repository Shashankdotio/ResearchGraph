
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from app.services.keyword_search import (
    search_keyword_chunks,
    tokenize,
)


def test_tokenize_lowercases_and_splits_text():
    assert tokenize("Multi-Head Attention in TRANSFORMERS") == [
        "multi",
        "head",
        "attention",
        "in",
        "transformers",
    ]


def test_tokenize_handles_empty_text():
    assert tokenize("   ") == []


def test_keyword_search_rejects_empty_query():
    db = MagicMock()

    with pytest.raises(ValueError, match="Search query cannot be empty"):
        search_keyword_chunks(db, "   ")


def test_keyword_search_rejects_invalid_limit():
    db = MagicMock()

    with pytest.raises(ValueError, match="Search limit must be positive"):
        search_keyword_chunks(db, "transformer", limit=0)



def test_keyword_search_returns_relevant_chunks():
    db = MagicMock()

    rows = [
        (
            1, 3, "Attention Is All You Need", 2, 2, 6,
            "The Transformer uses multi head self attention.",
        ),
        (
            2, 4, "Another Research Paper", 3, 1, 0,
            "Convolutional neural networks process images.",
        ),
        (
            3, 5, "Third Research Paper", 4, 3, 2,
            "Recurrent neural networks process sequences.",
        ),
    ]

    db.execute.return_value.all.return_value = rows

    results = search_keyword_chunks(
        db,
        "multi head self attention",
        limit=5,
    )

    assert len(results) >= 1
    assert results[0].chunk_id == 1
    assert results[0].paper_title == "Attention Is All You Need"
    assert results[0].bm25_score > 0


