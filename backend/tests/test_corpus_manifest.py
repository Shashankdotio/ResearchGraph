
from dataclasses import FrozenInstanceError

import pytest

from app.models.corpus_manifest import CorpusManifestEntry
from app.services.license_review import assess_license


@pytest.fixture
def valid_entry():
    return CorpusManifestEntry(
        paper_id="W123456",
        title="Attention Is All You Need",
        source="OpenAlex",
        pdf_url="https://example.org/paper.pdf",
        landing_page_url="https://example.org/paper",
        license=assess_license("cc-by"),
    )


def test_new_entry_defaults_to_pending_review(valid_entry):
    assert valid_entry.rights_review_status == "pending"
    assert valid_entry.download_approved is False
    assert valid_entry.redistribution_approved is False


def test_manifest_is_immutable(valid_entry):
    with pytest.raises(FrozenInstanceError):
        valid_entry.download_approved = True


def test_pending_entry_can_be_reviewed(valid_entry):
    reviewed = valid_entry.review_rights(
        reviewer="ResearchGraph Admin",
        status="approved",
        notes="License and source terms manually reviewed.",
        download_approved=True,
    )

    assert reviewed.rights_review_status == "approved"
    assert reviewed.download_approved is True
    assert reviewed.redistribution_approved is False

    # Original entry remains unchanged.
    assert valid_entry.rights_review_status == "pending"
    assert valid_entry.download_approved is False


def test_rejected_entry_cannot_have_permissions(valid_entry):
    with pytest.raises(ValueError):
        valid_entry.review_rights(
            reviewer="ResearchGraph Admin",
            status="rejected",
            notes="Insufficient rights information.",
            download_approved=True,
        )


def test_redistribution_requires_download_approval():
    with pytest.raises(ValueError):
        CorpusManifestEntry(
            paper_id="W123456",
            title="Example Paper",
            source="OpenAlex",
            pdf_url="https://example.org/paper.pdf",
            landing_page_url=None,
            license=assess_license("cc-by"),
            rights_review_status="approved",
            reviewer="ResearchGraph Admin",
            redistribution_approved=True,
        )


def test_approved_entry_can_allow_download():
    entry = CorpusManifestEntry(
        paper_id="W123456",
        title="Example Paper",
        source="OpenAlex",
        pdf_url="https://example.org/paper.pdf",
        landing_page_url=None,
        license=assess_license("cc-by"),
        rights_review_status="approved",
        reviewer="ResearchGraph Admin",
        download_approved=True,
    )

    assert entry.download_approved is True
    assert entry.redistribution_approved is False


def test_approved_entry_can_allow_both_permissions():
    entry = CorpusManifestEntry(
        paper_id="W123456",
        title="Example Paper",
        source="OpenAlex",
        pdf_url="https://example.org/paper.pdf",
        landing_page_url=None,
        license=assess_license("cc-by"),
        rights_review_status="approved",
        reviewer="ResearchGraph Admin",
        download_approved=True,
        redistribution_approved=True,
    )

    assert entry.download_approved is True
    assert entry.redistribution_approved is True


@pytest.mark.parametrize(
    "field,value",
    [
        ("paper_id", ""),
        ("title", ""),
        ("source", ""),
    ],
)
def test_required_fields_cannot_be_empty(field, value):
    arguments = {
        "paper_id": "W123456",
        "title": "Example Paper",
        "source": "OpenAlex",
        "pdf_url": None,
        "landing_page_url": None,
        "license": assess_license("cc-by"),
    }
    arguments[field] = value

    with pytest.raises(ValueError):
        CorpusManifestEntry(**arguments)
