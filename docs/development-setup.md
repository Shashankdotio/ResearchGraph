# Development setup

ResearchGraph uses a free-first, local-development workflow. Install only the layer you are actively working on; the full stack is deliberately not installed in one step.

## Prerequisites

- Git
- Python 3.11 or 3.12 (Python 3.12 is used in CI)
- Node.js 20.9 or later and npm
- Docker Desktop with Docker Compose

## 1. Clone and configure

```bash
git clone https://github.com/ssaumz/ResearchGraph.git
cd ResearchGraph
cp .env.example .env
```

Change the example passwords in `.env`. These are local-only values. Never commit `.env`.

## 2. Start PostgreSQL with pgvector

```bash
docker compose up -d postgres
```

PostgreSQL is available at localhost:5432.

Start Neo4j only when working on graph features:

```bash
docker compose --profile graph up -d neo4j
```

Neo4j Browser is available at http://localhost:7474.

Stop services with `docker compose down`. To also permanently delete local database volumes, use `docker compose down -v`.

## 3. Backend

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pytest
uvicorn app.main:app --reload
```

The existing paper API starter still uses SQLite. PostgreSQL/pgvector services and dependencies are scaffolding for the next migration; the API is not yet connected to PostgreSQL.

Install larger AI dependencies when beginning ingestion and retrieval:

```bash
pip install -r requirements-ai.txt
```

## 4. Frontend

In a new terminal:

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:3000.

## 5. Analytics engineering

```bash
cd pipelines
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Apache Airflow is installed separately using its official constraints file matched to the selected Python and Airflow versions. The full Airflow stack is resource-intensive.

## Notes

- CI currently tests only the backend's lightweight suite.
- Free hosting has quotas, cold starts, and storage limitations. Local development is the reliable baseline.
- Use only public metadata and PDFs whose licenses and terms permit the intended processing.
