"""Import backend/data/discovery/curated_corpus.json into PostgreSQL."""

import json
from pathlib import Path

from app.config import settings
from app.database import create_database_engine, create_session_factory
from app.services.curated_import import import_curated_corpus


BACKEND_ROOT = Path(__file__).resolve().parents[1]
CORPUS_PATH = BACKEND_ROOT / "data" / "discovery" / "curated_corpus.json"


def main() -> None:
    if not CORPUS_PATH.exists():
        raise SystemExit(
            f"Curated corpus not found: {CORPUS_PATH}\n"
            "Run scripts.build_curated_corpus first."
        )

    with CORPUS_PATH.open("r", encoding="utf-8") as file:
        payload = json.load(file)

    engine = create_database_engine(settings.database_url)
    session_factory = create_session_factory(engine)

    try:
        with session_factory() as db:
            summary = import_curated_corpus(db, payload)
    finally:
        engine.dispose()

    print("ResearchGraph curated metadata import")
    print("-------------------------------------")
    print(f"Records in curated file: {summary.retrieved}")
    print(f"New papers imported: {summary.imported}")
    print(f"Existing papers skipped: {summary.skipped}")
    print(f"Pending review rows created: {summary.reviews_created}")
    print("PDF downloads: none")
    print("Download approvals granted: none")
    print("Redistribution approvals granted: none")


if __name__ == "__main__":
    main()
