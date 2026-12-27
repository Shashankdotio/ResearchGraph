from app.services.openalex import (
    OpenAlexClient,
    classify_openalex_works,
    normalize_openalex_work,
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
            {"author": {"display_name": "Jane Smith"}},
            {"author": {"display_name": "John Doe"}},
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


def test_search_works_with_mocked_api(monkeypatch, tmp_path):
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

    client = OpenAlexClient(api_key="", cache_dir=tmp_path)
    papers = client.search_works("AI research", per_page=5)

    assert len(papers) == 1
    assert papers[0].source_id == "openalex:W999"
    assert papers[0].title == "Testing ResearchGraph"
    assert captured["params"]["search"] == "AI research"
    assert captured["params"]["per-page"] == 5
    assert "api_key" not in captured["params"]


def test_normalize_openalex_work_with_access_metadata():
    work = {
        "id": "https://openalex.org/W123",
        "title": "Open Research Paper",
        "open_access": {
            "is_oa": True,
            "oa_status": "gold",
        },
        "best_oa_location": {
            "pdf_url": "https://example.org/paper.pdf",
            "landing_page_url": "https://example.org/paper",
            "license": "cc-by",
            "version": "publishedVersion",
            "source": {
                "display_name": "Example Repository"
            },
        },
    }

    result = normalize_openalex_work(work)

    assert result.paper.source_id == "openalex:W123"
    assert result.paper.title == "Open Research Paper"
    assert result.access.is_oa is True
    assert result.access.oa_status == "gold"
    assert result.access.pdf_url == "https://example.org/paper.pdf"
    assert result.access.landing_page_url == "https://example.org/paper"
    assert result.access.license == "cc-by"
    assert result.access.version == "publishedVersion"
    assert result.access.repository == "Example Repository"


def test_normalize_openalex_work_without_access_metadata():
    work = {
        "id": "https://openalex.org/W456",
        "title": "Paper Without Access Information",
    }

    result = normalize_openalex_work(work)

    assert result.paper.source_id == "openalex:W456"
    assert result.access.is_oa is None
    assert result.access.oa_status is None
    assert result.access.pdf_url is None
    assert result.access.license is None
    assert result.access.repository is None


def test_normalize_openalex_work_with_missing_pdf_location():
    work = {
        "id": "https://openalex.org/W789",
        "title": "Open Access Without PDF URL",
        "open_access": {
            "is_oa": True,
            "oa_status": "green",
        },
        "best_oa_location": {
            "landing_page_url": "https://example.org/paper",
            "license": None,
        },
    }

    result = normalize_openalex_work(work)

    assert result.access.is_oa is True
    assert result.access.pdf_url is None
    assert result.access.landing_page_url == "https://example.org/paper"


def test_search_works_with_access_uses_mocked_api(monkeypatch, tmp_path):
    from app.services import openalex

    mock_response = {
        "results": [
            {
                "id": "https://openalex.org/W999",
                "title": "Open Access Research",
                "open_access": {
                    "is_oa": True,
                    "oa_status": "green",
                },
                "best_oa_location": {
                    "pdf_url": "https://example.org/research.pdf",
                    "license": "cc-by",
                },
            }
        ]
    }

    class MockResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return mock_response

    def mock_get(url, params, timeout, headers):
        return MockResponse()

    monkeypatch.setattr(openalex.httpx, "get", mock_get)

    client = OpenAlexClient(api_key="", cache_dir=tmp_path)
    results = client.search_works_with_access(
        "wearable sensors",
        per_page=5,
    )

    assert len(results) == 1
    assert results[0].paper.title == "Open Access Research"
    assert results[0].access.is_oa is True
    assert results[0].access.pdf_url == "https://example.org/research.pdf"


def test_openalex_api_key_is_sent_and_response_is_cached(monkeypatch, tmp_path):
    from app.services import openalex

    mock_response = {
        "results": [
            {
                "id": "https://openalex.org/W777",
                "title": "Cached Research Paper",
            }
        ]
    }
    calls = []

    class MockResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return mock_response

    def mock_get(url, params, timeout, headers):
        calls.append(params.copy())
        return MockResponse()

    monkeypatch.setattr(openalex.httpx, "get", mock_get)

    client = OpenAlexClient(
        api_key="test-key-do-not-use",
        cache_dir=tmp_path,
    )

    first = client.search_works("research graph caching", per_page=3)
    second = client.search_works("research graph caching", per_page=3)

    assert len(first) == 1
    assert len(second) == 1
    assert first[0].source_id == "openalex:W777"
    assert len(calls) == 1
    assert calls[0]["api_key"] == "test-key-do-not-use"

    cache_files = list(tmp_path.glob("*.json"))
    assert len(cache_files) == 1
    cached_text = cache_files[0].read_text(encoding="utf-8")
    assert "test-key-do-not-use" not in cached_text


def test_openalex_cache_can_be_disabled(monkeypatch, tmp_path):
    from app.services import openalex

    calls = []

    class MockResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"results": []}

    def mock_get(url, params, timeout, headers):
        calls.append(params)
        return MockResponse()

    monkeypatch.setattr(openalex.httpx, "get", mock_get)

    client = OpenAlexClient(
        api_key="",
        cache_dir=tmp_path,
        cache_ttl_seconds=0,
    )
    client.search_works("uncached query")
    client.search_works("uncached query")

    assert len(calls) == 2
    assert list(tmp_path.glob("*.json")) == []


def test_classify_openalex_works():
    works = [
        normalize_openalex_work({
            "id": "https://openalex.org/W1",
            "title": "OA Paper With PDF",
            "open_access": {"is_oa": True},
            "best_oa_location": {
                "pdf_url": "https://example.org/one.pdf"
            },
        }),
        normalize_openalex_work({
            "id": "https://openalex.org/W2",
            "title": "OA Paper Without PDF",
            "open_access": {"is_oa": True},
        }),
        normalize_openalex_work({
            "id": "https://openalex.org/W3",
            "title": "Closed Access Paper",
            "open_access": {"is_oa": False},
        }),
        normalize_openalex_work({
            "id": "https://openalex.org/W4",
            "title": "Unknown Access Paper",
        }),
    ]

    result = classify_openalex_works(works)

    assert len(result["oa_with_pdf"]) == 1
    assert len(result["oa_without_pdf"]) == 1
    assert len(result["not_oa"]) == 1
    assert len(result["unknown_access"]) == 1

    assert result["oa_with_pdf"][0].paper.title == "OA Paper With PDF"


def test_classify_openalex_works_with_empty_list():
    result = classify_openalex_works([])

    assert result == {
        "oa_with_pdf": [],
        "oa_without_pdf": [],
        "not_oa": [],
        "unknown_access": [],
    }


def test_search_pdf_candidates_filters_results(monkeypatch):
    from app.services import openalex

    mock_works = [
        normalize_openalex_work({
            "id": "https://openalex.org/W1",
            "title": "Downloadable OA Paper",
            "open_access": {"is_oa": True},
            "best_oa_location": {
                "pdf_url": "https://example.org/paper.pdf"
            },
        }),
        normalize_openalex_work({
            "id": "https://openalex.org/W2",
            "title": "OA Without PDF",
            "open_access": {"is_oa": True},
        }),
        normalize_openalex_work({
            "id": "https://openalex.org/W3",
            "title": "Closed Paper",
            "open_access": {"is_oa": False},
        }),
    ]

    monkeypatch.setattr(
        openalex.OpenAlexClient,
        "search_works_with_access",
        lambda self, query, per_page: mock_works,
    )

    client = OpenAlexClient()
    candidates = client.search_pdf_candidates(
        "transformers",
        per_page=5,
    )

    assert len(candidates) == 1
    assert candidates[0].paper.title == "Downloadable OA Paper"
