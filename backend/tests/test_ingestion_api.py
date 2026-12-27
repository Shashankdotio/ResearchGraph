from fastapi.testclient import TestClient

from app.main import create_app
from app.services.ingestion import IngestionSummary


def create_test_client(tmp_path):
    database_url = f"sqlite:///{tmp_path / 'test_ingestion_api.db'}"
    application = create_app(database_url, create_schema=True)
    return TestClient(application)


def test_openalex_ingestion_endpoint(monkeypatch, tmp_path):
    from app.api import ingestion

    def mock_ingestion(db, query, per_page):
        assert query == "transformer"
        assert per_page == 5

        return IngestionSummary(
            retrieved=5,
            imported=3,
            skipped=2,
        )

    monkeypatch.setattr(
        ingestion,
        "ingest_openalex_papers",
        mock_ingestion,
    )

    client = create_test_client(tmp_path)

    response = client.post(
        "/ingestion/openalex",
        json={"query": "transformer", "per_page": 5},
    )

    assert response.status_code == 200
    assert response.json() == {
        "retrieved": 5,
        "imported": 3,
        "skipped": 2,
    }


def test_openalex_ingestion_rejects_invalid_page_size(tmp_path):
    client = create_test_client(tmp_path)

    response = client.post(
        "/ingestion/openalex",
        json={"query": "transformer", "per_page": 101},
    )

    assert response.status_code == 422


def test_openalex_ingestion_rejects_missing_query(tmp_path):
    client = create_test_client(tmp_path)

    response = client.post(
        "/ingestion/openalex",
        json={"per_page": 5},
    )

    assert response.status_code == 422