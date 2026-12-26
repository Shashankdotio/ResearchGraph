import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator


@contextmanager
def get_connection(database_path: str | Path) -> Iterator[sqlite3.Connection]:
    """Open and reliably close a SQLite connection."""
    connection = sqlite3.connect(str(database_path))
    connection.row_factory = sqlite3.Row
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def initialize_database(database_path: str | Path) -> None:
    """Create the initial paper catalog table if it does not exist."""
    path = Path(database_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with get_connection(path) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS papers (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source_id TEXT NOT NULL UNIQUE,
                title TEXT NOT NULL,
                abstract TEXT,
                authors_json TEXT NOT NULL DEFAULT '[]',
                publication_year INTEGER,
                doi TEXT,
                venue TEXT,
                source_url TEXT,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )


def row_to_paper(row: sqlite3.Row) -> dict[str, Any]:
    """Convert a SQLite paper row into the public API representation."""
    paper = dict(row)
    paper["authors"] = json.loads(paper.pop("authors_json"))
    return paper
