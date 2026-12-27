
import json

from app.services.corpus_pipeline import (
    DEFAULT_TOPIC_QUERIES,
    run_corpus_discovery,
)
from app.services.openalex import normalize_openalex_work


class MockOpenAlexClient:
    def __init__(self, results_by_query):
        self.results_by_query = results_by_query
        self.calls = []

    def search_works_with_access(self, query, per_page):
        self.calls.append((query, per_page))
        return self.results_by_query.get(query, [])


def make_work(openalex_id, title, doi):
    return normalize_openalex_work({
        "id": f"https://openalex.org/{openalex_id}",
        "doi": doi,
        "title": title,
        "publication_year": 2024,
        "authorships": [],
        "open_access": {
            "is_oa": True,
            "oa_status": "gold",
        },
        "best_oa_location": {
            "pdf_url": f"https://example.org/{openalex_id}.pdf",
            "landing_page_url": f"https://example.org/{openalex_id}",
            "license": "cc-by",
            "version": "publishedVersion",
            "source": {
                "display_name": "Example Repository",
            },
        },
    })


def test_pipeline_discovers_and_exports_candidates(tmp_path):
    query = "transformer research"

    paper = make_work(
        "W1",
        "Attention Is All You Need",
        "10.1234/attention",
    )

    client = MockOpenAlexClient({
        query: [paper],
    })

    output_path = tmp_path / "catalog.json"

    candidates = run_corpus_discovery(
        client=client,
        output_path=output_path,
        topic_queries={"transformers": query},
        per_page=5,
    )

    assert len(candidates) == 1
    assert candidates[0].work.paper.title == (
        "Attention Is All You Need"
    )

    assert client.calls == [(query, 5)]

    exported = json.loads(
        output_path.read_text(encoding="utf-8")
    )

    assert len(exported) == 1
    assert exported[0]["matched_topics"] == ["transformers"]


def test_pipeline_uses_default_topic_queries(tmp_path):
    client = MockOpenAlexClient({
        query: []
        for query in DEFAULT_TOPIC_QUERIES.values()
    })

    output_path = tmp_path / "catalog.json"

    candidates = run_corpus_discovery(
        client=client,
        output_path=output_path,
    )

    assert candidates == []
    assert len(client.calls) == len(DEFAULT_TOPIC_QUERIES)

    called_queries = [call[0] for call in client.calls]

    assert set(called_queries) == set(
        DEFAULT_TOPIC_QUERIES.values()
    )

    assert output_path.exists()


def test_pipeline_exports_empty_catalog_when_no_candidates(tmp_path):
    query = "wearable sensors"

    client = MockOpenAlexClient({
        query: [],
    })

    output_path = tmp_path / "empty.json"

    run_corpus_discovery(
        client=client,
        output_path=output_path,
        topic_queries={"wearables": query},
    )

    exported = json.loads(
        output_path.read_text(encoding="utf-8")
    )

    assert exported == []


def test_pipeline_deduplicates_across_topics(tmp_path):
    paper_a = make_work(
        "W1",
        "Shared Research Paper",
        "10.1234/shared",
    )

    paper_b = make_work(
        "W2",
        "Another Research Paper",
        "10.1234/another",
    )

    client = MockOpenAlexClient({
        "transformers": [paper_a],
        "time series": [paper_a, paper_b],
    })

    output_path = tmp_path / "catalog.json"

    candidates = run_corpus_discovery(
        client=client,
        output_path=output_path,
        topic_queries={
            "transformers": "transformers",
            "time_series": "time series",
        },
    )

    assert len(candidates) == 2

    shared_paper = next(
        candidate
        for candidate in candidates
        if candidate.work.paper.doi == "10.1234/shared"
    )

    assert shared_paper.matched_topics == [
        "transformers",
        "time_series",
    ]


def test_pipeline_respects_custom_page_size(tmp_path):
    query = "sequence models"

    client = MockOpenAlexClient({
        query: [],
    })

    run_corpus_discovery(
        client=client,
        output_path=tmp_path / "catalog.json",
        topic_queries={"sequence_models": query},
        per_page=25,
    )

    assert client.calls == [(query, 25)]
