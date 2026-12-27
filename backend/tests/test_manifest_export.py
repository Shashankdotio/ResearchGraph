
import json

import pytest

from app.models.corpus_manifest import CorpusManifestEntry
from app.services.corpus_export import (
    export_manifest_to_json,
    import_manifest_from_json,
)
from app.services.license_review import assess_license


@pytest.fixture
def pending_entry():
    return CorpusManifestEntry(
        paper_id="openalex:W123456",
        title="Attention Is All You Need",
        source="OpenAlex",
        pdf_url="https://example.org/paper.pdf",
        landing_page_url="https://example.org/paper",
        license=assess_license("cc-by"),
    )


@pytest.fixture
def approved_entry(pending_entry):
    return pending_entry.review_rights(
        reviewer="ResearchGraph Admin",
        status="approved",
        notes="Source license and download terms manually reviewed.",
        download_approved=True,
        redistribution_approved=True,
    )


def test_export_manifest_creates_json_file(
    tmp_path, pending_entry
):
    output = tmp_path / "manifest.json"

    count = export_manifest_to_json(
        [pending_entry],
        output,
    )

    assert count == 1
    assert output.exists()

    data = json.loads(output.read_text())

    assert data["schema_version"] == 1
    assert len(data["entries"]) == 1


def test_export_preserves_rights_information(
    tmp_path, approved_entry
):
    output = tmp_path / "manifest.json"

    export_manifest_to_json([approved_entry], output)

    data = json.loads(output.read_text())
    record = data["entries"][0]

    assert record["rights_review_status"] == "approved"
    assert record["download_approved"] is True
    assert record["redistribution_approved"] is True
    assert record["reviewer"] == "ResearchGraph Admin"


def test_import_preserves_pending_entry(
    tmp_path, pending_entry
):
    output = tmp_path / "manifest.json"

    export_manifest_to_json([pending_entry], output)

    imported = import_manifest_from_json(output)

    assert len(imported) == 1
    assert imported[0].paper_id == pending_entry.paper_id
    assert imported[0].rights_review_status == "pending"
    assert imported[0].download_approved is False
    assert imported[0].redistribution_approved is False


def test_round_trip_preserves_approved_rights(
    tmp_path, approved_entry
):
    output = tmp_path / "manifest.json"

    export_manifest_to_json([approved_entry], output)

    imported = import_manifest_from_json(output)

    entry = imported[0]

    assert entry.rights_review_status == "approved"
    assert entry.download_approved is True
    assert entry.redistribution_approved is True
    assert entry.reviewer == "ResearchGraph Admin"
    assert (
        entry.review_notes
        == "Source license and download terms manually reviewed."
    )


def test_import_recalculates_license_classification(
    tmp_path, pending_entry
):
    output = tmp_path / "manifest.json"

    export_manifest_to_json([pending_entry], output)

    data = json.loads(output.read_text())

    # Attempt to tamper with the classification.
    data["entries"][0]["license"]["license_type"] = "public_domain"
    data["entries"][0]["license"]["license_name"] = "Public Domain"

    output.write_text(json.dumps(data))

    imported = import_manifest_from_json(output)

    assert imported[0].license.license_type == "creative_commons"
    assert imported[0].license.license_name == "CC BY"


def test_import_rejects_invalid_permission_combinations(
    tmp_path, pending_entry
):
    output = tmp_path / "manifest.json"

    export_manifest_to_json([pending_entry], output)

    data = json.loads(output.read_text())
    data["entries"][0]["download_approved"] = True

    output.write_text(json.dumps(data))

    with pytest.raises(ValueError):
        import_manifest_from_json(output)


def test_import_rejects_unsupported_schema_version(
    tmp_path, pending_entry
):
    output = tmp_path / "manifest.json"

    export_manifest_to_json([pending_entry], output)

    data = json.loads(output.read_text())
    data["schema_version"] = 999

    output.write_text(json.dumps(data))

    with pytest.raises(ValueError):
        import_manifest_from_json(output)


def test_import_rejects_duplicate_paper_ids(
    tmp_path, pending_entry
):
    output = tmp_path / "manifest.json"

    export_manifest_to_json(
        [pending_entry, pending_entry],
        output,
    )

    with pytest.raises(ValueError):
        import_manifest_from_json(output)


def test_export_empty_manifest(tmp_path):
    output = tmp_path / "empty_manifest.json"

    count = export_manifest_to_json([], output)

    assert count == 0

    imported = import_manifest_from_json(output)

    assert imported == []
