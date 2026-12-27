
import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.services.hybrid_search import HybridSearchResult
from app.services.reranking import RerankedSearchResult


@pytest.fixture
def client(tmp_path):
    database_url = f"sqlite:///{tmp_path / 'hybrid_search_test.db'}"
    application = create_app(
        database_url=database_url,
        create_schema=True,
    )
    with TestClient(application) as test_client:
        yield test_client
    application.state.engine.dispose()


def test_hybrid_search_endpoint_returns_reranked_results(
    client, monkeypatch
):
    from app.api import search as search_api

    mock_candidates = [
        HybridSearchResult(
            chunk_id=10,
            paper_id=5,
            paper_title="Attention Is All You Need",
            document_id=3,
            page_number=2,
            chunk_index=0,
            text="Transformers use self-attention mechanisms.",
            rrf_score=0.032,
            semantic_rank=1,
            keyword_rank=2,
        )
    ]

    mock_reranked = [
        RerankedSearchResult(
            chunk_id=10,
            paper_id=5,
            paper_title="Attention Is All You Need",
            document_id=3,
            page_number=2,
            chunk_index=0,
            text="Transformers use self-attention mechanisms.",
            rrf_score=0.032,
            semantic_rank=1,
            keyword_rank=2,
            reranker_score=5.94,
        )
    ]

    monkeypatch.setattr(
        search_api,
        "search_hybrid_chunks",
        lambda db, query, limit, candidate_limit: mock_candidates,
    )

    monkeypatch.setattr(
        search_api,
        "rerank_results",
        lambda query, results, limit: mock_reranked,
    )

    response = client.post(
        "/search/hybrid",
        json={
            "query": "How do transformers use attention?",
            "limit": 5,
            "candidate_limit": 20,
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["query"] == "How do transformers use attention?"
    assert data["total"] == 1

    result = data["results"][0]

    assert result["paper_title"] == "Attention Is All You Need"
    assert result["page_number"] == 2
    assert result["rrf_score"] == pytest.approx(0.032)
    assert result["reranker_score"] == pytest.approx(5.94)
    assert result["semantic_rank"] == 1
    assert result["keyword_rank"] == 2


def test_hybrid_search_rejects_empty_query(client):
    response = client.post(
        "/search/hybrid",
        json={
            "query": "",
            "limit": 5,
            "candidate_limit": 20,
        },
    )

    assert response.status_code == 422


def test_hybrid_search_rejects_invalid_limit(client):
    response = client.post(
        "/search/hybrid",
        json={
            "query": "Transformer attention",
            "limit": 0,
            "candidate_limit": 20,
        },
    )

    assert response.status_code == 422


def test_hybrid_search_rejects_invalid_candidate_limit(client):
    response = client.post(
        "/search/hybrid",
        json={
            "query": "Transformer attention",
            "limit": 5,
            "candidate_limit": 101,
        },
    )

    assert response.status_code == 422


def test_hybrid_search_returns_empty_results(client, monkeypatch):
    from app.api import search as search_api

    monkeypatch.setattr(
        search_api,
        "search_hybrid_chunks",
        lambda db, query, limit, candidate_limit: [],
    )

    monkeypatch.setattr(
        search_api,
        "rerank_results",
        lambda query, results, limit: [],
    )

    response = client.post(
        "/search/hybrid",
        json={
            "query": "A topic with no matching passages",
            "limit": 5,
            "candidate_limit": 20,
        },
    )

    assert response.status_code == 200
    assert response.json()["total"] == 0
    assert response.json()["results"] == []
