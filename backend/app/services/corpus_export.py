
import json
from pathlib import Path

from app.services.corpus_discovery import CorpusCandidate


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
    """Export discovered candidates to a JSON file.

    Returns the number of exported papers.
    """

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
