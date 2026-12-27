
import pytest
from sqlalchemy import select

from app.main import create_app
from app.models.database import PaperRecord
from app.models.paper import PaperCreate
from app.services.ingestion import ingest_openalex_papers


class MockOpenAlexClient:
    """Fake OpenAlex client for isolated tests."""

    def __init__(self, papers):
        self.papers = papers
        self.last_query = None
        self.last_per_page = None

    def search_works(self, query, per_page=10):
        self.last_query = query
        self.last_per_page = per_page
        return self.papers


@pytest.fixture
def db_session(tmp_path):
    """Create an isolated SQLite database for each test."""

    database_url = f"sqlite:///{tmp_path / 'ingestion_test.db'}"
    application = create_app(database_url, create_schema=True)
    db = application.state.session_factory()

    try:
        yield db
    finally:
        db.close()
        application.state.engine.dispose()


def make_paper(source_id, title):
    return PaperCreate(
        source_id=source_id,
        title=title,
        authors=["ResearchGraph Team"],
        publication_year=2026,
    )


def test_ingestion_imports_new_papers(db_session):
    papers = [
        make_paper("openalex:W001", "Paper One"),
        make_paper("openalex:W002", "Paper Two"),
    ]

    client = MockOpenAlexClient(papers)

    result = ingest_openalex_papers(
        db=db_session,
        query="artificial intelligence",
        per_page=10,
        client=client,
    )

    assert result.retrieved == 2
    assert result.imported == 2
    assert result.skipped == 0

    assert client.last_query == "artificial intelligence"
    assert client.last_per_page == 10

    stored_papers = db_session.scalars(
        select(PaperRecord)
    ).all()

    assert len(stored_papers) == 2


def test_ingestion_skips_existing_papers(db_session):
    existing = PaperRecord(
        source_id="openalex:W001",
        title="Existing Paper",
        authors=[],
    )

    db_session.add(existing)
    db_session.commit()

    papers = [
        make_paper("openalex:W001", "Existing Paper"),
        make_paper("openalex:W002", "New Paper"),
    ]

    client = MockOpenAlexClient(papers)

    result = ingest_openalex_papers(
        db=db_session,
        query="machine learning",
        client=client,
    )

    assert result.retrieved == 2
    assert result.imported == 1
    assert result.skipped == 1

    stored_papers = db_session.scalars(
        select(PaperRecord)
    ).all()

    assert len(stored_papers) == 2


def test_ingestion_is_idempotent(db_session):
    papers = [
        make_paper("openalex:W001", "Paper One"),
        make_paper("openalex:W002", "Paper Two"),
    ]

    client = MockOpenAlexClient(papers)

    first_result = ingest_openalex_papers(
        db=db_session,
        query="deep learning",
        client=client,
    )

    second_result = ingest_openalex_papers(
        db=db_session,
        query="deep learning",
        client=client,
    )

    assert first_result.imported == 2
    assert second_result.imported == 0
    assert second_result.skipped == 2

    stored_papers = db_session.scalars(
        select(PaperRecord)
    ).all()

    assert len(stored_papers) == 2


def test_ingestion_handles_empty_results(db_session):
    client = MockOpenAlexClient([])

    result = ingest_openalex_papers(
        db=db_session,
        query="unknown research topic",
        client=client,
    )

    assert result.retrieved == 0
    assert result.imported == 0
    assert result.skipped == 0


def test_ingestion_handles_duplicate_ids_in_same_batch(db_session):
    papers = [
        make_paper("openalex:W001", "Paper One"),
        make_paper("openalex:W001", "Paper One Duplicate"),
    ]

    client = MockOpenAlexClient(papers)

    result = ingest_openalex_papers(
        db=db_session,
        query="transformers",
        client=client,
    )

    assert result.retrieved == 2
    assert result.imported == 1
    assert result.skipped == 1

    stored_papers = db_session.scalars(
        select(PaperRecord)
    ).all()

    assert len(stored_papers) == 1
