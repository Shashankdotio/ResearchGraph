import pytest

from app.services.curated_corpus import (
    CURATED_PAPERS,
    build_curated_corpus,
    validate_curated_corpus,
)


def make_catalog():
    return [
        {
            "source_id": source_id,
            "title": f"Paper {index}",
            "open_access": {"license": "cc-by"},
            "matched_topics": [],
        }
        for index, source_id in enumerate(CURATED_PAPERS)
    ]


def test_build_curated_corpus_creates_expected_shortlist():
    payload = build_curated_corpus(make_catalog())

    assert len(payload["papers"]) == 20
    assert payload["target_size"] == 20
    assert all(paper["curation"]["status"] == "shortlisted"
               for paper in payload["papers"])


def test_build_preserves_source_metadata_and_adds_reason():
    payload = build_curated_corpus(make_catalog())
    paper = payload["papers"][0]

    assert paper["title"].startswith("Paper ")
    assert paper["curation"]["inclusion_reason"]
    assert paper["source_verification"]["status"] == "pending"


def test_rights_are_pending_and_permissions_disabled_by_default():
    payload = build_curated_corpus(make_catalog())

    for paper in payload["papers"]:
        assert paper["rights"]["review_status"] == "pending"
        assert paper["rights"]["download_approved"] is False
        assert paper["rights"]["redistribution_approved"] is False


def test_missing_shortlisted_source_fails():
    catalog = make_catalog()[:-1]

    with pytest.raises(ValueError, match="missing from the discovery catalog"):
        build_curated_corpus(catalog)


def test_duplicate_source_ids_fail_validation():
    payload = build_curated_corpus(make_catalog())
    payload["papers"].append(payload["papers"][0])

    with pytest.raises(ValueError, match="duplicate source IDs"):
        validate_curated_corpus(payload)


def test_cannot_approve_download_before_rights_review():
    payload = build_curated_corpus(make_catalog())
    payload["papers"][0]["rights"]["download_approved"] = True

    with pytest.raises(ValueError, match="before rights approval"):
        validate_curated_corpus(payload)


def test_redistribution_requires_download_approval():
    payload = build_curated_corpus(make_catalog())
    rights = payload["papers"][0]["rights"]
    rights["review_status"] = "approved"
    rights["redistribution_approved"] = True

    with pytest.raises(ValueError, match="requires download approval"):
        validate_curated_corpus(payload)


def test_approved_download_requires_no_redistribution():
    payload = build_curated_corpus(make_catalog())
    rights = payload["papers"][0]["rights"]
    rights["review_status"] = "approved"
    rights["download_approved"] = True

    validate_curated_corpus(payload)
