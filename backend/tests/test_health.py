
from fastapi.testclient import TestClient

from app.main import create_app


def create_test_client(tmp_path, database_name="test.db"):
    database_url = f"sqlite:///{tmp_path / database_name}"
    application = create_app(database_url, create_schema=True)
    return TestClient(application)


def test_health_check(tmp_path):
    client = create_test_client(tmp_path)

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_create_and_list_papers(tmp_path):
    client = create_test_client(tmp_path)

    payload = {
        "source_id": "arxiv:1706.03762",
        "title": "Attention Is All You Need",
        "abstract": "A paper introducing the Transformer architecture.",
        "authors": ["Ashish Vaswani", "Noam Shazeer"],
        "publication_year": 2017,
    }

    create_response = client.post("/papers", json=payload)

    assert create_response.status_code == 201
    assert create_response.json()["title"] == "Attention Is All You Need"

    list_response = client.get("/papers")

    assert list_response.status_code == 200
    assert list_response.json()["total"] == 1
    assert len(list_response.json()["items"]) == 1


def test_duplicate_source_id_returns_conflict(tmp_path):
    client = create_test_client(tmp_path)

    payload = {
        "source_id": "arxiv:1706.03762",
        "title": "Attention Is All You Need",
    }

    first_response = client.post("/papers", json=payload)
    second_response = client.post("/papers", json=payload)

    assert first_response.status_code == 201
    assert second_response.status_code == 409


def test_get_missing_paper_returns_404(tmp_path):
    client = create_test_client(tmp_path)

    response = client.get("/papers/999")

    assert response.status_code == 404
    assert response.json()["detail"] == "Paper not found."


def test_get_existing_paper_returns_paper(tmp_path):
    client = create_test_client(tmp_path)

    payload = {
        "source_id": "arxiv:1706.03762",
        "title": "Attention Is All You Need",
    }

    create_response = client.post("/papers", json=payload)
    paper_id = create_response.json()["id"]

    response = client.get(f"/papers/{paper_id}")

    assert response.status_code == 200
    assert response.json()["id"] == paper_id
    assert response.json()["title"] == "Attention Is All You Need"


def test_paper_list_pagination(tmp_path):
    client = create_test_client(tmp_path)

    for number in range(3):
        response = client.post(
            "/papers",
            json={
                "source_id": f"arxiv:pagination-{number}",
                "title": f"Test Paper {number}",
            },
        )
        assert response.status_code == 201

    response = client.get("/papers?limit=2&offset=1")

    assert response.status_code == 200
    data = response.json()

    assert data["total"] == 3
    assert data["limit"] == 2
    assert data["offset"] == 1
    assert len(data["items"]) == 2
    assert data["items"][0]["title"] == "Test Paper 1"
