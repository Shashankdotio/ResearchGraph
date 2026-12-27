
import pytest

from app.services.corpus_discovery import (
    discover_open_access_candidates,
)
from app.services.openalex import normalize_openalex_work


class MockOpenAlexClient:
    """Mock OpenAlex client that returns predefined search results."""

    def __init__(self, results_by_query):
        self.results_by_query = results_by_query
        self.calls = []

    def search_works_with_access(self, query, per_page):
        self.calls.append({
            "query": query,
            "per_page": per_page,
        })
        return self.results_by_query.get(query, [])


def make_work(
    openalex_id,
    title,
    doi=None,
    is_oa=True,
    pdf_url="https://example.org/paper.pdf",
):
    """Create a normalized OpenAlex work for testing."""

    return normalize_openalex_work({
        "id": f"https://openalex.org/{openalex_id}",
        "doi": doi,
        "title": title,
        "open_access": {
            "is_oa": is_oa,
            "oa_status": "gold" if is_oa else None,
        },
        "best_oa_location": {
            "pdf_url": pdf_url,
        },
    })


def test_discover_open_access_candidates():
    transformer_paper = make_work(
        "W1",
        "Attention Is All You Need",
        doi="10.1234/transformer",
    )

    lstm_paper = make_work(
        "W2",
        "Sequence Modeling with LSTMs",
        doi="10.1234/lstm",
    )

    client = MockOpenAlexClient({
        "transformers": [transformer_paper],
        "lstm": [lstm_paper],
    })

    topics = {
        "transformers": "transformers",
        "sequence_models": "lstm",
    }

    results = discover_open_access_candidates(
        client,
        topics,
        per_page=5,
    )

    assert len(results) == 2
    assert results[0].work.paper.title == "Attention Is All You Need"
    assert results[1].work.paper.title == "Sequence Modeling with LSTMs"

    assert results[0].matched_topics == ["transformers"]
    assert results[1].matched_topics == ["sequence_models"]

    assert len(client.calls) == 2


def test_discovery_deduplicates_by_doi():
    first_version = make_work(
        "W1",
        "Research Paper",
        doi="10.1234/shared",
    )

    second_version = make_work(
        "W2",
        "Research Paper",
        doi="https://doi.org/10.1234/shared",
    )

    client = MockOpenAlexClient({
        "transformers": [first_version],
        "forecasting": [second_version],
    })

    topics = {
        "transformers": "transformers",
        "forecasting": "forecasting",
    }

    results = discover_open_access_candidates(client, topics)

    assert len(results) == 1
    assert results[0].matched_topics == [
        "transformers",
        "forecasting",
    ]


def test_discovery_deduplicates_by_openalex_id_without_doi():
    first_result = make_work(
        "W100",
        "Paper Without DOI",
        doi=None,
    )

    second_result = make_work(
        "W100",
        "Paper Without DOI",
        doi=None,
    )

    client = MockOpenAlexClient({
        "transformers": [first_result],
        "forecasting": [second_result],
    })

    topics = {
        "transformers": "transformers",
        "forecasting": "forecasting",
    }

    results = discover_open_access_candidates(client, topics)

    assert len(results) == 1
    assert results[0].matched_topics == [
        "transformers",
        "forecasting",
    ]


def test_discovery_excludes_non_oa_and_missing_pdf():
    works = [
        make_work(
            "W1",
            "Open Access With PDF",
            is_oa=True,
            pdf_url="https://example.org/one.pdf",
        ),
        make_work(
            "W2",
            "Closed Access Paper",
            is_oa=False,
            pdf_url="https://example.org/two.pdf",
        ),
        make_work(
            "W3",
            "Open Access Without PDF",
            is_oa=True,
            pdf_url=None,
        ),
        make_work(
            "W4",
            "Unknown Access Paper",
            is_oa=None,
            pdf_url="https://example.org/four.pdf",
        ),
    ]

    client = MockOpenAlexClient({
        "transformers": works,
    })

    results = discover_open_access_candidates(
        client,
        {"transformers": "transformers"},
    )

    assert len(results) == 1
    assert results[0].work.paper.title == "Open Access With PDF"


def test_discovery_rejects_empty_topics():
    client = MockOpenAlexClient({})

    with pytest.raises(
        ValueError,
        match="At least one topic query is required.",
    ):
        discover_open_access_candidates(client, {})


def test_discovery_rejects_invalid_page_size():
    client = MockOpenAlexClient({})

    with pytest.raises(
        ValueError,
        match="per_page must be between 1 and 100.",
    ):
        discover_open_access_candidates(
            client,
            {"transformers": "transformers"},
            per_page=101,
        )


def test_discovery_rejects_empty_topic_name():
    client = MockOpenAlexClient({})

    with pytest.raises(
        ValueError,
        match="Topic names cannot be empty.",
    ):
        discover_open_access_candidates(
            client,
            {" ": "transformers"},
        )


def test_discovery_rejects_empty_search_query():
    client = MockOpenAlexClient({})

    with pytest.raises(
        ValueError,
        match="Search query for topic 'transformers' cannot be empty.",
    ):
        discover_open_access_candidates(
            client,
            {"transformers": " "},
        )
