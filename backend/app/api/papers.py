import json
import sqlite3

from fastapi import APIRouter, HTTPException, Query, Request, status

from app.db import get_connection, row_to_paper
from app.models.paper import PaperCreate, PaperList, PaperRead

router = APIRouter(prefix="/papers", tags=["papers"])


@router.post("", response_model=PaperRead, status_code=status.HTTP_201_CREATED)
def create_paper(payload: PaperCreate, request: Request) -> PaperRead:
    """Add a paper's bibliographic metadata to the local catalog."""
    database_path = request.app.state.database_path

    try:
        with get_connection(database_path) as connection:
            cursor = connection.execute(
                """
                INSERT INTO papers (
                    source_id, title, abstract, authors_json,
                    publication_year, doi, venue, source_url
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    payload.source_id,
                    payload.title,
                    payload.abstract,
                    json.dumps(payload.authors),
                    payload.publication_year,
                    payload.doi,
                    payload.venue,
                    payload.source_url,
                ),
            )
            row = connection.execute(
                "SELECT * FROM papers WHERE id = ?", (cursor.lastrowid,)
            ).fetchone()
    except sqlite3.IntegrityError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="A paper with this source_id already exists.",
        ) from exc

    return PaperRead(**row_to_paper(row))


@router.get("", response_model=PaperList)
def list_papers(
    request: Request,
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> PaperList:
    """Return papers in stable insertion order with pagination."""
    with get_connection(request.app.state.database_path) as connection:
        total = connection.execute("SELECT COUNT(*) FROM papers").fetchone()[0]
        rows = connection.execute(
            "SELECT * FROM papers ORDER BY id LIMIT ? OFFSET ?", (limit, offset)
        ).fetchall()

    return PaperList(
        items=[PaperRead(**row_to_paper(row)) for row in rows],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get("/{paper_id}", response_model=PaperRead)
def get_paper(paper_id: int, request: Request) -> PaperRead:
    """Fetch one paper by its internal catalog ID."""
    with get_connection(request.app.state.database_path) as connection:
        row = connection.execute(
            "SELECT * FROM papers WHERE id = ?", (paper_id,)
        ).fetchone()

    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Paper not found.",
        )

    return PaperRead(**row_to_paper(row))
