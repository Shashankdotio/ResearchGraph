import os
from pathlib import Path

from fastapi import FastAPI

from app.api.papers import router as papers_router
from app.db import initialize_database


def create_app(database_path: str | Path | None = None) -> FastAPI:
    """Create the API application, optionally using a dedicated SQLite database."""
    resolved_path = Path(
        database_path or os.getenv("RESEARCHGRAPH_DB_PATH", "researchgraph.db")
    )
    initialize_database(resolved_path)

    application = FastAPI(
        title="ResearchGraph API",
        description="Research evidence intelligence API",
        version="0.2.0",
    )
    application.state.database_path = resolved_path
    application.include_router(papers_router)

    @application.get("/health", tags=["health"])
    def health_check() -> dict[str, str]:
        """Basic liveness endpoint for local development and deployment checks."""
        return {"status": "ok"}

    return application


app = create_app()
