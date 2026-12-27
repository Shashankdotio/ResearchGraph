
import json

from app.services.corpus_discovery import CorpusCandidate
from app.services.corpus_export import (
    candidate_to_dict,
    export_candidates_to_json,
)
from app.services.openalex import normalize_openalex_work


def make_candidate():
    work = normalize_openalex_work({
        "id": "https://openalex.org/W123",
        "doi": "https://doi.org/10.1234/example",
        "title": "Attention Is All You Need",
        "publication_year": 2017,
        "authorships": [
            {
                "author": {
                    "display_name": "Ashish Vaswani"
                }
            }
        ],
        "primary_location": {
            "source": {
                "display_name": "NeurIPS"
            },
            "landing_page_url": "https://example.org/paper",
        },
        "abstract_inverted_index": None,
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
    })

    return CorpusCandidate(
        work=work,
        matched_topics=["transformers", "attention"],
    )


def test_candidate_to_dict_preserves_metadata():
    candidate = make_candidate()

    result = candidate_to_dict(candidate)

    assert result["title"] == "Attention Is All You Need"
    assert result["publication_year"] == 2017
    assert result["doi"] == "10.1234/example"
    assert result["matched_topics"] == [
        "transformers",
        "attention",
    ]

    assert result["open_access"]["is_oa"] is True
    assert result["open_access"]["license"] == "cc-by"
    assert result["open_access"]["pdf_url"] == (
        "https://example.org/paper.pdf"
    )


def test_export_candidates_creates_json_file(tmp_path):
    candidate = make_candidate()
    output_path = tmp_path / "catalog.json"

    count = export_candidates_to_json(
        [candidate],
        output_path,
    )

    assert count == 1
    assert output_path.exists()

    exported_data = json.loads(
        output_path.read_text(encoding="utf-8")
    )

    assert len(exported_data) == 1
    assert exported_data[0]["title"] == (
        "Attention Is All You Need"
    )


def test_export_creates_missing_parent_directories(tmp_path):
    candidate = make_candidate()
    output_path = tmp_path / "exports" / "research" / "catalog.json"

    count = export_candidates_to_json(
        [candidate],
        output_path,
    )

    assert count == 1
    assert output_path.exists()


def test_export_empty_candidate_list(tmp_path):
    output_path = tmp_path / "empty_catalog.json"

    count = export_candidates_to_json(
        [],
        output_path,
    )

    assert count == 0
    assert json.loads(
        output_path.read_text(encoding="utf-8")
    ) == []


def test_export_preserves_unicode(tmp_path):
    candidate = make_candidate()
    output_path = tmp_path / "unicode_catalog.json"

    candidate.work.paper.title = "研究論文 — Transformer"

    export_candidates_to_json(
        [candidate],
        output_path,
    )

    content = output_path.read_text(encoding="utf-8")

    assert "研究論文" in content
    assert "\\u7814" not in content
