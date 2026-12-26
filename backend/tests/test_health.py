from fastapi.testclient import TestClient

from app.main import create_app


def test_health_check(tmp_path) -> None:
    client = TestClient(create_app(tmp_path / "health.db"))
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_create_and_list_papers(tmp_path) -> None:
    client = TestClient(create_app(tmp_path / "papers.db"))
    payload = {
        "source_id": "arxiv:2401.01234",
        "title": "A Study of Research Evidence",
        "abstract": "A short abstract.",
        "authors": ["A. Researcher", "B. Scientist"],
        "publication_year": 2024,
        "source_url": "https://arxiv.org/abs/2401.01234",
    }

    created = client.post("/papers", json=payload)
    assert created.status_code == 201
    assert created.json()["source_id"] == payload["source_id"]
    assert created.json()["authors"] == payload["authors"]

    listed = client.get("/papers")
    assert listed.status_code == 200
    assert listed.json()["total"] == 1
    assert listed.json()["items"][0]["title"] == payload["title"]


def test_duplicate_source_id_returns_conflict(tmp_path) -> None:
    client = TestClient(create_app(tmp_path / "duplicates.db"))
    payload = {
        "source_id": "openalex:W123",
        "title": "Duplicate check",
    }

    assert client.post("/papers", json=payload).status_code == 201
    duplicate = client.post("/papers", json=payload)

    assert duplicate.status_code == 409
    assert duplicate.json()["detail"] == "A paper with this source_id already exists."


def test_get_missing_paper_returns_404(tmp_path) -> None:
    client = TestClient(create_app(tmp_path / "missing.db"))

    response = client.get("/papers/999")

    assert response.status_code == 404
