
import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.services.semantic_search import SearchResult


@pytest.fixture
def client(tmp_path):
    database_url = f"sqlite:///{tmp_path / 'semantic_search_test.db'}"
    application = create_app(
        database_url=database_url,
        create_schema=True,
    )
    with TestClient(application) as test_client:
        yield test_client
    application.state.engine.dispose()


def test_semantic_search_endpoint_returns_results(client, monkeypatch):
    from app.api import search as search_api

    mock_results = [
        SearchResult(
            chunk_id=10,
            paper_id=5,
            paper_title="Attention Is All You Need",
            document_id=3,
            page_number=2,
            chunk_index=0,
            text="Transformers use attention mechanisms.",
            cosine_distance=0.12,
        )
    ]

    monkeypatch.setattr(
        search_api,
        "search_similar_chunks",
        lambda db, query, limit: mock_results,
    )

    response = client.post(
        "/search/semantic",
        json={
            "query": "How do transformers use attention?",
            "limit": 5,
        },
    )

    assert response.status_code == 200

    data = response.json()
    assert data["query"] == "How do transformers use attention?"
    assert data["total"] == 1
    assert data["results"][0]["paper_title"] == "Attention Is All You Need"
    assert data["results"][0]["page_number"] == 2
    assert data["results"][0]["cosine_distance"] == pytest.approx(0.12)
    assert data["results"][0]["similarity_score"] == pytest.approx(0.88)


def test_semantic_search_rejects_empty_query(client):
    response = client.post(
        "/search/semantic",
        json={"query": "", "limit": 5},
    )

    assert response.status_code == 422


def test_semantic_search_rejects_invalid_limit(client):
    response = client.post(
        "/search/semantic",
        json={
            "query": "Transformer attention",
            "limit": 0,
        },
    )

    assert response.status_code == 422


def test_semantic_search_returns_empty_results(client, monkeypatch):
    from app.api import search as search_api

    monkeypatch.setattr(
        search_api,
        "search_similar_chunks",
        lambda db, query, limit: [],
    )

    response = client.post(
        "/search/semantic",
        json={
            "query": "A topic with no matching passages",
            "limit": 5,
        },
    )

    assert response.status_code == 200
    assert response.json()["total"] == 0
    assert response.json()["results"] == []
