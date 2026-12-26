
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import select, text

from app.config import settings
from app.database import create_database_engine, create_session_factory
from app.models.database import PaperRecord


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SQLITE_PATH = PROJECT_ROOT / "backend" / "researchgraph.db"


def migrate():
    if not SQLITE_PATH.exists():
        raise FileNotFoundError(f"SQLite database not found: {SQLITE_PATH}")

    # Open the original SQLite database in read-only mode.
    connection = sqlite3.connect(
        f"{SQLITE_PATH.resolve().as_uri()}?mode=ro",
        uri=True,
    )
    connection.row_factory = sqlite3.Row

    try:
        rows = connection.execute(
            "SELECT * FROM papers ORDER BY id"
        ).fetchall()
    finally:
        connection.close()

    engine = create_database_engine(settings.database_url)
    SessionFactory = create_session_factory(engine)

    migrated = 0
    skipped = 0

    try:
        with SessionFactory.begin() as session:
            for row in rows:
                existing = session.scalar(
                    select(PaperRecord).where(
                        PaperRecord.source_id == row["source_id"]
                    )
                )

                if existing:
                    if existing.id != row["id"]:
                        raise ValueError(
                            f"Source ID {row['source_id']} already exists "
                            f"with PostgreSQL ID {existing.id}, but SQLite "
                            f"has ID {row['id']}. Manual reconciliation required."
                        )

                    print(f"Already migrated; skipping: {row['source_id']}")
                    skipped += 1
                    continue

                id_conflict = session.get(PaperRecord, row["id"])

                if id_conflict:
                    raise ValueError(
                        f"PostgreSQL ID {row['id']} is already occupied by "
                        f"{id_conflict.source_id}. Manual reconciliation required."
                    )

                created_at = datetime.fromisoformat(row["created_at"])

                # The original SQLite timestamps are timezone-naive.
                # Treat them as UTC to preserve the original clock time.
                if created_at.tzinfo is None:
                    created_at = created_at.replace(tzinfo=timezone.utc)

                paper = PaperRecord(
                    id=row["id"],
                    source_id=row["source_id"],
                    title=row["title"],
                    abstract=row["abstract"],
                    authors=json.loads(row["authors_json"]),
                    publication_year=row["publication_year"],
                    doi=row["doi"],
                    venue=row["venue"],
                    source_url=row["source_url"],
                    created_at=created_at,
                )

                session.add(paper)
                session.flush()

                print(f"Migrated ID {paper.id}: {paper.title}")
                migrated += 1

            # Synchronize PostgreSQL's auto-increment sequence.
            session.execute(
                text("""
                    SELECT setval(
                        pg_get_serial_sequence('papers', 'id'),
                        COALESCE(MAX(id), 1),
                        MAX(id) IS NOT NULL
                    )
                    FROM papers
                """)
            )

        print("\nMigration completed.")
        print(f"Records migrated: {migrated}")
        print(f"Records skipped: {skipped}")

    finally:
        engine.dispose()


if __name__ == "__main__":
    migrate()
