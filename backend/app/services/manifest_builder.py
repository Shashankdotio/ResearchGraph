
from app.models.corpus_manifest import CorpusManifestEntry
from app.services.corpus_discovery import CorpusCandidate
from app.services.license_review import assess_license


def candidate_to_manifest_entry(
    candidate: CorpusCandidate,
) -> CorpusManifestEntry:
    """
    Convert an OpenAlex corpus candidate into a rights-review manifest entry.

    No download or redistribution permissions are granted automatically.
    """

    work = candidate.work
    paper = work.paper
    access = work.access

    return CorpusManifestEntry(
        paper_id=paper.source_id,
        title=paper.title,
        source="OpenAlex",
        pdf_url=access.pdf_url,
        landing_page_url=access.landing_page_url,
        license=assess_license(access.license),
    )


def build_corpus_manifest(
    candidates: list[CorpusCandidate],
) -> list[CorpusManifestEntry]:
    """
    Convert discovered candidates into manifest entries.

    Deduplicates entries using their paper IDs.
    """

    manifest_by_id: dict[str, CorpusManifestEntry] = {}

    for candidate in candidates:
        entry = candidate_to_manifest_entry(candidate)

        if entry.paper_id not in manifest_by_id:
            manifest_by_id[entry.paper_id] = entry

    return list(manifest_by_id.values())
