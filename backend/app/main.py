
from app.api.ingestion import router as ingestion_router
from fastapi import FastAPI
from app.api.documents import router as documents_router
from app.api.papers import router as papers_router
from app.config import settings
from app.database import Base, create_database_engine, create_session_factory


def create_app(
    database_url: str | None = None,
    create_schema: bool = False,
) -> FastAPI:
    """Create the ResearchGraph API application."""

    resolved_url = database_url or settings.database_url
    engine = create_database_engine(resolved_url)
    session_factory = create_session_factory(engine)

    application = FastAPI(
        title="ResearchGraph API",
        description="Research evidence intelligence API",
        version="0.3.0",
    )

    application.state.engine = engine
    application.state.session_factory = session_factory
    application.include_router(papers_router)
    application.include_router(ingestion_router)
    application.include_router(documents_router)
    application.include_router(papers_router)
    application.include_router(documents_router)
    application.include_router(documents_router)

    # Used by isolated tests, not production startup.
    if create_schema:
        Base.metadata.create_all(bind=engine)

    application.include_router(papers_router)
    application.include_router(ingestion_router)

    @application.get("/health", tags=["health"])
    def health_check() -> dict[str, str]:
        return {"status": "ok"}

    return application


app = create_app()
