from collections.abc import Generator

from fastapi import Request
from sqlalchemy.orm import Session


def get_db(request: Request) -> Generator[Session, None, None]:
    """Provide a database session for each API request."""
    db = request.app.state.session_factory()
    try:
        yield db
    finally:
        db.close()