"""Import the reviewed shortlist metadata into the persistent paper catalog.

This operation imports metadata only. It never downloads PDFs or grants
source-verification, download, or redistribution permissions.
"""

from dataclasses import dataclass
from typing import Any

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.models.database import PaperRecord
from app.models.source_verification import PaperSourceReview
from app.models.paper import PaperCreate
from app.services.curated_corpus import validate_curated_corpus


@dataclass(frozen=True)
class CuratedImportSummary:
    retrieved: int
    imported: int
    skipped: int
    reviews_created: int


def _paper_payload(record: dict[str, Any]) -> PaperCreate:
    """Validate and select only fields persisted in the paper catalog."""
    return PaperCreate.model_validate(
        {
            "source_id": record.get("source_id"),
            "title": record.get("title"),
            "abstract": record.get("abstract"),
            "authors": record.get("authors") or [],
            "publication_year": record.get("publication_year"),
            "doi": record.get("doi"),
            "venue": record.get("venue"),
            "source_url": record.get("source_url"),
        }
    )


def import_curated_corpus(
    db: Session,
    payload: dict[str, Any],
) -> CuratedImportSummary:
    """Idempotently import curated paper metadata and pending review rows."""
    validate_curated_corpus(payload)
    records = payload["papers"]

    validated = [_paper_payload(record) for record in records]
    source_ids = [paper.source_id for paper in validated]

    existing_records = db.scalars(
        select(PaperRecord).where(PaperRecord.source_id.in_(source_ids))
    ).all() if source_ids else []
    existing_by_source = {paper.source_id: paper for paper in existing_records}

    existing_review_ids = set(
        db.scalars(
            select(PaperSourceReview.paper_id).where(
                PaperSourceReview.paper_id.in_(
                    [paper.id for paper in existing_records]
                )
            )
        ).all()
    ) if existing_records else set()

    imported = 0
    skipped = 0
    reviews_created = 0

    for paper_data in validated:
        existing = existing_by_source.get(paper_data.source_id)

        if existing is not None:
            skipped += 1
            if existing.id not in existing_review_ids:
                db.add(PaperSourceReview(paper_id=existing.id))
                db.flush()
                existing_review_ids.add(existing.id)
                reviews_created += 1
            continue

        record = PaperRecord(
            source_id=paper_data.source_id,
            title=paper_data.title,
            abstract=paper_data.abstract,
            authors=paper_data.authors,
            publication_year=paper_data.publication_year,
            doi=paper_data.doi,
            venue=paper_data.venue,
            source_url=paper_data.source_url,
        )

        try:
            with db.begin_nested():
                db.add(record)
                db.flush()
                db.add(PaperSourceReview(paper_id=record.id))
                db.flush()

            imported += 1
            reviews_created += 1
            existing_by_source[paper_data.source_id] = record
            existing_review_ids.add(record.id)
        except IntegrityError:
            # A concurrent importer may have inserted the same source ID.
            skipped += 1

    db.commit()

    return CuratedImportSummary(
        retrieved=len(validated),
        imported=imported,
        skipped=skipped,
        reviews_created=reviews_created,
    )
