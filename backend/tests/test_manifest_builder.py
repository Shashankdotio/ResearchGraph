
from app.services.corpus_discovery import CorpusCandidate
from app.services.manifest_builder import (
    build_corpus_manifest,
    candidate_to_manifest_entry,
)
from app.services.openalex import (
    OpenAccessMetadata,
    OpenAlexWork,
)
from app.models.paper import PaperCreate


def make_candidate(
    source_id="openalex:W123456",
    license="cc-by",
    topic="Transformers",
):
    paper = PaperCreate(
        source_id=source_id,
        title="Attention Is All You Need",
        abstract="A paper about Transformer architecture.",
        authors=["Ashish Vaswani"],
        publication_year=2017,
        doi="10.48550/arXiv.1706.03762",
        venue="NeurIPS",
        source_url="https://openalex.org/W123456",
    )

    access = OpenAccessMetadata(
        is_oa=True,
        oa_status="gold",
        pdf_url="https://example.org/paper.pdf",
        landing_page_url="https://example.org/paper",
        license=license,
        version="publishedVersion",
        repository="Example Repository",
    )

    work = OpenAlexWork(
        paper=paper,
        access=access,
    )

    return CorpusCandidate(
        work=work,
        matched_topics=[topic],
    )


def test_candidate_converts_to_manifest_entry():
    candidate = make_candidate()

    entry = candidate_to_manifest_entry(candidate)

    assert entry.paper_id == "openalex:W123456"
    assert entry.title == "Attention Is All You Need"
    assert entry.source == "OpenAlex"
    assert entry.pdf_url == "https://example.org/paper.pdf"
    assert entry.landing_page_url == "https://example.org/paper"


def test_license_metadata_is_assessed():
    entry = candidate_to_manifest_entry(make_candidate())

    assert entry.license.reported_license == "cc-by"
    assert entry.license.license_type == "creative_commons"
    assert entry.license.review_required is True


def test_manifest_entries_start_without_permissions():
    entry = candidate_to_manifest_entry(make_candidate())

    assert entry.rights_review_status == "pending"
    assert entry.download_approved is False
    assert entry.redistribution_approved is False


def test_missing_license_is_preserved_for_review():
    entry = candidate_to_manifest_entry(
        make_candidate(license=None)
    )

    assert entry.license.license_type == "missing"
    assert entry.license.review_required is True


def test_manifest_builder_converts_multiple_candidates():
    candidates = [
        make_candidate(source_id="openalex:W1"),
        make_candidate(source_id="openalex:W2"),
    ]

    manifest = build_corpus_manifest(candidates)

    assert len(manifest) == 2
    assert manifest[0].paper_id == "openalex:W1"
    assert manifest[1].paper_id == "openalex:W2"


def test_manifest_builder_deduplicates_papers():
    candidates = [
        make_candidate(source_id="openalex:W1"),
        make_candidate(source_id="openalex:W1"),
    ]

    manifest = build_corpus_manifest(candidates)

    assert len(manifest) == 1
    assert manifest[0].paper_id == "openalex:W1"


def test_empty_candidate_list_returns_empty_manifest():
    assert build_corpus_manifest([]) == []
