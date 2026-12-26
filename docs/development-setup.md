
# ResearchGraph — Development Setup

ResearchGraph uses a free-first, local-development workflow.
The backend uses FastAPI, SQLAlchemy, PostgreSQL, pgvector, and Alembic.

## Prerequisites

- Git
- Python 3.12
- Node.js 20.9 or later and npm
- Docker Desktop with Docker Compose

## 1. Clone the repository

```bash
git clone https://github.com/ssaumz/ResearchGraph.git
cd ResearchGraph
```

## 2. Configure environment variables

```bash
cp .env.example .env
```

Configure your local PostgreSQL credentials and connection URL.

Never commit `.env` or expose database credentials.

## 3. Start PostgreSQL

```bash
docker compose up -d postgres
```

PostgreSQL runs locally on port 5432 with pgvector enabled.

Verify the container:

```bash
docker compose ps
```

Optional: Start Neo4j when working on graph features.

```bash
docker compose --profile graph up -d neo4j
```

Neo4j Browser: http://localhost:7474

## 4. Set up the Python environment

From the project root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r backend/requirements.txt
```

## 5. Initialize the database

Move into the backend directory:

```bash
cd backend
```

Apply database migrations:

```bash
alembic upgrade head
```

This creates the application schema in PostgreSQL.

To inspect migration status:

```bash
alembic current
```

## 6. Run the backend API

```bash
uvicorn app.main:app --reload
```

API documentation:

http://127.0.0.1:8000/docs

Health endpoint:

http://127.0.0.1:8000/health

## 7. Run backend tests

From the backend directory:

```bash
python -m pytest -v
```

Tests use isolated temporary SQLite databases.
The application itself uses PostgreSQL.

## 8. Frontend

Open a separate terminal:

```bash
cd ResearchGraph/frontend
npm install
npm run dev
```

Frontend:

http://localhost:3000

## 9. SQLite data migration

For developers migrating an existing local SQLite catalog:

```bash
cd ResearchGraph/backend
python -m scripts.migrate_sqlite_to_postgres
```

The script reads `researchgraph.db` in read-only mode and migrates its paper records into PostgreSQL.

This is an optional operation for existing SQLite installations, not required for a fresh setup.

## 10. AI dependencies

Install larger AI dependencies when beginning ingestion and retrieval:

```bash
pip install -r requirements-ai.txt
```

Apache Airflow is installed separately using its official constraints file matched to the selected Python and Airflow versions.

## Development notes

- PostgreSQL is the primary application database.
- SQLAlchemy handles ORM operations.
- Alembic manages schema migrations.
- pgvector supports future semantic similarity search.
- Neo4j is optional until graph features are implemented.
- Never commit `.env`, local database files, or credentials.
- Use only public metadata and PDFs whose licenses permit the intended processing.
- Free hosting has quotas, cold starts, and storage limitations.
