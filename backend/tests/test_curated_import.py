import pytest
from sqlalchemy import select

from app.main import create_app
from app.models.database import PaperRecord
from app.models.source_verification import PaperSourceReview
from app.services.curated_import import import_curated_corpus


@pytest.fixture
def db_session(tmp_path):
    database_url = f"sqlite:///{tmp_path / 'curated_import_test.db'}"
    application = create_app(database_url, create_schema=True)
    db = application.state.session_factory()
    try:
        yield db
    finally:
        db.close()
        application.state.engine.dispose()


def make_payload(records):
    return {
        "schema_version": 1,
        "papers": [
            {
                "source_id": f"openalex:W{index:03d}",
                "title": f"Research paper {index}",
                "abstract": f"Abstract {index}",
                "authors": ["Author One"],
                "publication_year": 2025,
                "doi": None,
                "venue": "Research Journal",
                "source_url": f"https://openalex.org/W{index:03d}",
                "curation": {
                    "status": "shortlisted",
                    "topics": ["time_series"],
                    "inclusion_reason": "Relevant time-series research.",
                    "priority": "high",
                },
                "source_verification": {"status": "pending"},
                "rights": {
                    "review_status": "pending",
                    "download_approved": False,
                    "redistribution_approved": False,
                },
            }
            for index in records
        ],
    }


def test_import_creates_papers_and_pending_reviews(db_session):
    result = import_curated_corpus(db_session, make_payload([1, 2]))

    assert result.retrieved == 2
    assert result.imported == 2
    assert result.skipped == 0
    assert result.reviews_created == 2

    papers = db_session.scalars(select(PaperRecord)).all()
    reviews = db_session.scalars(select(PaperSourceReview)).all()

    assert len(papers) == 2
    assert len(reviews) == 2
    assert all(review.source_status == "pending" for review in reviews)
    assert all(review.rights_status == "pending" for review in reviews)
    assert all(review.download_approved is False for review in reviews)
    assert all(review.redistribution_approved is False for review in reviews)


def test_import_is_idempotent(db_session):
    payload = make_payload([1, 2])

    first = import_curated_corpus(db_session, payload)
    second = import_curated_corpus(db_session, payload)

    assert first.imported == 2
    assert second.imported == 0
    assert second.skipped == 2
    assert second.reviews_created == 0

    assert len(db_session.scalars(select(PaperRecord)).all()) == 2
    assert len(db_session.scalars(select(PaperSourceReview)).all()) == 2


def test_import_adds_missing_review_for_existing_paper(db_session):
    db_session.add(
        PaperRecord(
            source_id="openalex:W001",
            title="Already cataloged",
            authors=[],
        )
    )
    db_session.commit()

    result = import_curated_corpus(db_session, make_payload([1]))

    assert result.imported == 0
    assert result.skipped == 1
    assert result.reviews_created == 1
    assert len(db_session.scalars(select(PaperSourceReview)).all()) == 1


def test_import_rejects_invalid_curated_rights(db_session):
    payload = make_payload([1])
    payload["papers"][0]["rights"]["redistribution_approved"] = True

    with pytest.raises(ValueError, match="Redistribution approval requires"):
        import_curated_corpus(db_session, payload)

    assert db_session.scalars(select(PaperRecord)).all() == []
