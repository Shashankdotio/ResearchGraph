
from app.services.openalex import (
    OpenAlexClient,
    normalize_work,
    reconstruct_abstract,
)


def test_reconstruct_abstract():
    inverted_index = {
        "Transformers": [0],
        "are": [1],
        "powerful": [2],
        "models": [3],
    }

    result = reconstruct_abstract(inverted_index)

    assert result == "Transformers are powerful models"


def test_reconstruct_abstract_with_missing_data():
    assert reconstruct_abstract(None) is None
    assert reconstruct_abstract({}) is None


def test_normalize_work():
    work = {
        "id": "https://openalex.org/W123456",
        "doi": "https://doi.org/10.1234/example",
        "title": "A Research Paper",
        "publication_year": 2025,
        "authorships": [
            {
                "author": {"display_name": "Jane Smith"}
            },
            {
                "author": {"display_name": "John Doe"}
            },
        ],
        "primary_location": {
            "source": {"display_name": "Research Journal"}
        },
        "abstract_inverted_index": {
            "This": [0],
            "is": [1],
            "a": [2],
            "test.": [3],
        },
    }

    paper = normalize_work(work)

    assert paper.source_id == "openalex:W123456"
    assert paper.title == "A Research Paper"
    assert paper.doi == "10.1234/example"
    assert paper.publication_year == 2025
    assert paper.authors == ["Jane Smith", "John Doe"]
    assert paper.venue == "Research Journal"
    assert paper.abstract == "This is a test."


def test_normalize_work_with_missing_optional_fields():
    work = {
        "id": "https://openalex.org/W789",
        "title": "Paper Without Metadata",
    }

    paper = normalize_work(work)

    assert paper.source_id == "openalex:W789"
    assert paper.authors == []
    assert paper.abstract is None
    assert paper.doi is None
    assert paper.venue is None


def test_search_works_rejects_empty_query():
    client = OpenAlexClient()

    try:
        client.search_works("   ")
        assert False, "Expected ValueError"
    except ValueError as error:
        assert str(error) == "Search query cannot be empty."


def test_search_works_rejects_invalid_page_size():
    client = OpenAlexClient()

    try:
        client.search_works("transformers", per_page=101)
        assert False, "Expected ValueError"
    except ValueError as error:
        assert str(error) == "per_page must be between 1 and 100."


def test_search_works_with_mocked_api(monkeypatch):
    from app.services import openalex

    mock_response = {
        "results": [
            {
                "id": "https://openalex.org/W999",
                "title": "Testing ResearchGraph",
                "publication_year": 2026,
                "authorships": [
                    {"author": {"display_name": "ResearchGraph Team"}}
                ],
            }
        ]
    }

    captured = {}

    class MockResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return mock_response

    def mock_get(url, params, timeout, headers):
        captured["url"] = url
        captured["params"] = params
        return MockResponse()

    monkeypatch.setattr(openalex.httpx, "get", mock_get)

    client = OpenAlexClient()
    papers = client.search_works("AI research", per_page=5)

    assert len(papers) == 1
    assert papers[0].source_id == "openalex:W999"
    assert papers[0].title == "Testing ResearchGraph"
    assert captured["params"]["search"] == "AI research"
    assert captured["params"]["per-page"] == 5
