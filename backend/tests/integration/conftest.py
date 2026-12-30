"""Fixtures for tests that run against the dedicated PostgreSQL test database.

The schema must already exist. Apply the Alembic migrations to the test
database before running these tests.
"""

import os
from collections.abc import Callable, Generator

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import Connection, Engine, create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import ArgumentError
from sqlalchemy.orm import Session

from app.api.dependencies import get_db


TEST_DATABASE_NAME = "researchgraph_test"

# URL query options that would make the driver connect somewhere other than
# the database named in the URL path.
FORBIDDEN_URL_OPTIONS = ("dbname", "service")


def _read_test_database_url() -> str:
    """Return TEST_DATABASE_URL after checking it, without connecting.

    Failure messages never include the URL, which may contain a password.
    """
    database_url = os.environ.get("TEST_DATABASE_URL", "").strip()
    if not database_url:
        pytest.fail(
            "TEST_DATABASE_URL is not set. PostgreSQL integration tests need "
            f"the URL of the '{TEST_DATABASE_NAME}' database.",
            pytrace=False,
        )

    try:
        url = make_url(database_url)
    except (ArgumentError, ValueError):
        pytest.fail("TEST_DATABASE_URL is not a valid database URL.", pytrace=False)

    if url.get_backend_name() != "postgresql":
        pytest.fail("TEST_DATABASE_URL must be a PostgreSQL URL.", pytrace=False)

    if url.database != TEST_DATABASE_NAME or any(
        option in url.query for option in FORBIDDEN_URL_OPTIONS
    ):
        pytest.fail(
            f"TEST_DATABASE_URL must name the '{TEST_DATABASE_NAME}' database "
            "and must not override it with query options. Refusing to connect.",
            pytrace=False,
        )

    return database_url


def _verify_test_database(connection: Connection) -> None:
    """Ask the server which database this connection is really using."""
    if connection.dialect.name != "postgresql":
        pytest.fail("Integration tests require PostgreSQL.", pytrace=False)

    database_name = connection.scalar(text("SELECT current_database()"))
    if database_name != TEST_DATABASE_NAME:
        pytest.fail(
            f"Connected to '{database_name}', not '{TEST_DATABASE_NAME}'. "
            "Refusing to run.",
            pytrace=False,
        )


def _connect(engine: Engine) -> Connection:
    """Open a connection without leaking the password if it fails.

    pytest's traceback for a driver error prints the connection arguments,
    including the password, so report only the error type.
    """
    try:
        return engine.connect()
    except Exception as error:
        pytest.fail(
            f"Could not connect to the test database ({type(error).__name__}). "
            "Check that PostgreSQL is running and TEST_DATABASE_URL is correct.",
            pytrace=False,
        )


@pytest.fixture(scope="session")
def postgres_engine() -> Generator[Engine, None, None]:
    """Provide an engine that is verified to point at the test database."""
    engine = create_engine(_read_test_database_url(), pool_pre_ping=True)
    try:
        with _connect(engine) as connection:
            _verify_test_database(connection)
        yield engine
    finally:
        engine.dispose()


@pytest.fixture
def postgres_session(postgres_engine: Engine) -> Generator[Session, None, None]:
    """Provide a Session whose changes are rolled back after the test.

    session.commit() and session.rollback() act on a savepoint inside an outer
    transaction that is always rolled back. Database sequences are not
    transactional, so generated IDs still advance.
    """
    with _connect(postgres_engine) as connection:
        transaction = connection.begin()
        try:
            with Session(
                bind=connection,
                join_transaction_mode="create_savepoint",
                autoflush=False,
                expire_on_commit=False,
            ) as session:
                yield session
        finally:
            transaction.rollback()


def _import_create_app(database_url: str) -> Callable[..., FastAPI]:
    """Import the application factory without using the development database.

    Importing app.main loads settings and builds a module-level app. Setting
    DATABASE_URL for the import makes both use the test database instead of
    the value in .env. The previous environment is restored afterwards.
    """
    with pytest.MonkeyPatch.context() as environment:
        environment.setenv("DATABASE_URL", database_url)
        from app.main import create_app

    return create_app


@pytest.fixture
def api_app(postgres_session: Session) -> Generator[FastAPI, None, None]:
    """Provide an application whose requests use the test's session.

    Every request shares postgres_session, so endpoint commits are rolled back
    with the rest of the test.
    """
    database_url = _read_test_database_url()
    create_app = _import_create_app(database_url)
    application = create_app(database_url, create_schema=False)

    def override_get_db() -> Generator[Session, None, None]:
        # The postgres_session fixture owns the session, so do not close it.
        yield postgres_session

    application.dependency_overrides[get_db] = override_get_db
    try:
        yield application
    finally:
        application.dependency_overrides.clear()
        application.state.engine.dispose()


@pytest.fixture
def api_client(api_app: FastAPI) -> Generator[TestClient, None, None]:
    """Provide an HTTP client for the integration test application."""
    with TestClient(api_app) as client:
        yield client
