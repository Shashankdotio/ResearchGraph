
import json
from pathlib import Path
from typing import Any

from app.models.corpus_manifest import CorpusManifestEntry
from app.services.corpus_discovery import CorpusCandidate
from app.services.license_review import assess_license


MANIFEST_SCHEMA_VERSION = 1


def candidate_to_dict(candidate: CorpusCandidate) -> dict:
    """Convert a discovered paper into a JSON-serializable record."""

    paper = candidate.work.paper
    access = candidate.work.access

    return {
        "source_id": paper.source_id,
        "title": paper.title,
        "doi": paper.doi,
        "abstract": paper.abstract,
        "authors": paper.authors,
        "publication_year": paper.publication_year,
        "venue": paper.venue,
        "source_url": paper.source_url,
        "open_access": {
            "is_oa": access.is_oa,
            "status": access.oa_status,
            "pdf_url": access.pdf_url,
            "landing_page_url": access.landing_page_url,
            "license": access.license,
            "version": access.version,
            "repository": access.repository,
        },
        "matched_topics": candidate.matched_topics,
    }


def export_candidates_to_json(
    candidates: list[CorpusCandidate],
    output_path: str | Path,
) -> int:
    """Export discovered candidates to a JSON file."""

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    records = [
        candidate_to_dict(candidate)
        for candidate in candidates
    ]

    with path.open("w", encoding="utf-8") as file:
        json.dump(
            records,
            file,
            indent=2,
            ensure_ascii=False,
        )

    return len(records)


def manifest_entry_to_dict(
    entry: CorpusManifestEntry,
) -> dict:
    """Convert a manifest entry into a JSON-serializable record."""

    return {
        "paper_id": entry.paper_id,
        "title": entry.title,
        "source": entry.source,
        "pdf_url": entry.pdf_url,
        "landing_page_url": entry.landing_page_url,
        "license": {
            "reported_license": entry.license.reported_license,
            "normalized_license": entry.license.normalized_license,
            "license_name": entry.license.license_name,
            "license_type": entry.license.license_type,
            "review_required": entry.license.review_required,
        },
        "rights_review_status": entry.rights_review_status,
        "download_approved": entry.download_approved,
        "redistribution_approved": entry.redistribution_approved,
        "reviewer": entry.reviewer,
        "review_notes": entry.review_notes,
    }


def export_manifest_to_json(
    entries: list[CorpusManifestEntry],
    output_path: str | Path,
) -> int:
    """Export a complete rights-review manifest to JSON."""

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "entries": [
            manifest_entry_to_dict(entry)
            for entry in entries
        ],
    }

    with path.open("w", encoding="utf-8") as file:
        json.dump(
            payload,
            file,
            indent=2,
            ensure_ascii=False,
        )

    return len(entries)


def _required_string(
    record: dict[str, Any],
    field: str,
) -> str:
    value = record.get(field)

    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Invalid or missing field: {field}")

    return value


def _optional_string(
    record: dict[str, Any],
    field: str,
) -> str | None:
    value = record.get(field)

    if value is not None and not isinstance(value, str):
        raise ValueError(f"Invalid field: {field}")

    return value


def manifest_entry_from_dict(
    record: dict[str, Any],
) -> CorpusManifestEntry:
    """Reconstruct and validate one manifest entry."""

    if not isinstance(record, dict):
        raise ValueError("Manifest entry must be a JSON object.")

    license_data = record.get("license")

    if not isinstance(license_data, dict):
        raise ValueError("Missing or invalid license information.")

    reported_license = license_data.get("reported_license")

    if reported_license is not None and not isinstance(
        reported_license, str
    ):
        raise ValueError("Invalid reported license.")

    # Recalculate the license classification rather than trusting
    # classification fields supplied by an imported JSON file.
    license_assessment = assess_license(reported_license)

    download_approved = record.get("download_approved", False)
    redistribution_approved = record.get(
        "redistribution_approved", False
    )

    if not isinstance(download_approved, bool):
        raise ValueError("download_approved must be a boolean.")

    if not isinstance(redistribution_approved, bool):
        raise ValueError("redistribution_approved must be a boolean.")

    return CorpusManifestEntry(
        paper_id=_required_string(record, "paper_id"),
        title=_required_string(record, "title"),
        source=_required_string(record, "source"),
        pdf_url=_optional_string(record, "pdf_url"),
        landing_page_url=_optional_string(
            record, "landing_page_url"
        ),
        license=license_assessment,
        rights_review_status=record.get(
            "rights_review_status", "pending"
        ),
        download_approved=download_approved,
        redistribution_approved=redistribution_approved,
        reviewer=_optional_string(record, "reviewer"),
        review_notes=_optional_string(record, "review_notes"),
    )


def import_manifest_from_json(
    input_path: str | Path,
) -> list[CorpusManifestEntry]:
    """Load a manifest from JSON and validate every entry."""

    path = Path(input_path)

    with path.open("r", encoding="utf-8") as file:
        payload = json.load(file)

    if not isinstance(payload, dict):
        raise ValueError("Manifest file must contain a JSON object.")

    if payload.get("schema_version") != MANIFEST_SCHEMA_VERSION:
        raise ValueError("Unsupported manifest schema version.")

    records = payload.get("entries")

    if not isinstance(records, list):
        raise ValueError("Manifest entries must be a list.")

    entries = [
        manifest_entry_from_dict(record)
        for record in records
    ]

    paper_ids = [entry.paper_id for entry in entries]

    if len(paper_ids) != len(set(paper_ids)):
        raise ValueError("Manifest contains duplicate paper IDs.")

    return entries
