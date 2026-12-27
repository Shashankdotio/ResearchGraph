
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.models.database import PaperRecord
from app.services.openalex import OpenAlexClient


@dataclass(frozen=True)
class IngestionSummary:
    """Summary of a research-paper ingestion operation."""

    retrieved: int
    imported: int
    skipped: int


def ingest_openalex_papers(
    db: Session,
    query: str,
    per_page: int = 10,
    client: OpenAlexClient | None = None,
) -> IngestionSummary:
    """
    Retrieve papers from OpenAlex and persist new records.

    Existing papers are skipped using their unique source IDs.
    Database savepoints protect the batch from individual
    duplicate-insert conflicts.
    """

    if client is None:
        client = OpenAlexClient()

    # 1. Retrieve and normalize papers from OpenAlex.
    papers = client.search_works(
        query=query,
        per_page=per_page,
    )

    if not papers:
        return IngestionSummary(
            retrieved=0,
            imported=0,
            skipped=0,
        )

    # 2. Find records that already exist in PostgreSQL.
    source_ids = [paper.source_id for paper in papers]

    existing_ids = set(
        db.scalars(
            select(PaperRecord.source_id).where(
                PaperRecord.source_id.in_(source_ids)
            )
        ).all()
    )

    imported = 0
    skipped = 0

    # 3. Insert new records, skipping existing or concurrent duplicates.
    for paper in papers:
        if paper.source_id in existing_ids:
            skipped += 1
            continue

        record = PaperRecord(
            source_id=paper.source_id,
            title=paper.title,
            abstract=paper.abstract,
            authors=paper.authors,
            publication_year=paper.publication_year,
            doi=paper.doi,
            venue=paper.venue,
            source_url=paper.source_url,
        )

        try:
            with db.begin_nested():
                db.add(record)
                db.flush()

            imported += 1
            existing_ids.add(paper.source_id)

        except IntegrityError:
            # Another request may have inserted this source ID.
            skipped += 1

    # 4. Commit all successful insertions together.
    db.commit()

    return IngestionSummary(
        retrieved=len(papers),
        imported=imported,
        skipped=skipped,
    )
