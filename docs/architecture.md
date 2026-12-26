# ResearchGraph architecture

## Product goal

Build an evidence-first research intelligence platform that demonstrates modern full-stack, Applied AI, and data engineering practices. Core search and comparison must remain useful without a hosted generative model.

## Target technology decisions

| Concern | Technology |
|---|---|
| Web application | Next.js + React + TypeScript |
| API | Python + FastAPI + Pydantic |
| Relational data | PostgreSQL + SQLAlchemy |
| Vector search | pgvector |
| Graph store | Neo4j Community Edition |
| PDF parsing | PyMuPDF |
| Keyword retrieval | BM25 |
| Embeddings | Sentence Transformers (benchmark BGE/E5 models) |
| Reranking | Sentence Transformers CrossEncoder |
| Agent workflows | LangGraph |
| Tool interoperability | Model Context Protocol (MCP) |
| Ingestion orchestration | Apache Airflow |
| Analytics engineering | dbt Core + DuckDB |
| Evaluation | pytest + Ragas / DeepEval |
| Observability | Langfuse + OpenTelemetry |
| Local services / CI | Docker Compose + GitHub Actions |

## System flow

1. Discover scholarly metadata from public sources such as OpenAlex and arXiv, respecting API terms and rate limits.
2. Orchestrate repeatable ingestion jobs with Airflow.
3. Parse permitted PDFs with PyMuPDF and preserve page/section locations.
4. Normalize papers, passages, authors, methods, datasets, metrics, and claims with stable IDs.
5. Store metadata and passages in PostgreSQL; store embeddings using pgvector.
6. Retrieve candidates with BM25 and vector similarity, fuse rankings, then rerank with a CrossEncoder.
7. Extract typed evidence records and retain exact source paper and passage IDs.
8. Build tested analytical models with dbt Core + DuckDB.
9. Store provenance-aware relationships in Neo4j.
10. Use LangGraph for bounded multi-step research workflows and human review.
11. Expose search, compare, and graph functions through an MCP server.
12. Serve the product through a Next.js UI and FastAPI endpoints.

## Agent boundaries

Agents must not invent evidence or silently fill missing fields. Tools return structured records with source references. Workflows may clarify a question, retrieve and rerank evidence, expand relevant graph context, assemble comparisons, and answer with passage-level citations. They must abstain when evidence is insufficient.

Use deterministic code for arithmetic, metric normalization, deduplication, and table generation. Use language models only where language understanding or synthesis adds value.

## Evaluation and observability

- Retrieval: Recall@K, MRR, and nDCG on manually reviewed queries.
- Reranking: compare baseline and reranked results.
- Extraction: precision, recall, and F1 against labeled evidence.
- Grounding: citation precision and whether passages support their associated claims.
- Agent workflow: tool-selection success, task completion, unsupported-claim rate, latency, and recovery.
- Operations: trace request and tool spans with OpenTelemetry; inspect model/workflow traces with Langfuse.

Version evaluation data, prompts, and schemas. A model's self-reported confidence is not a quality metric.

## Free-first operating model

- Run PostgreSQL/pgvector and Neo4j locally with Docker Compose.
- Run embedding and reranking models locally where hardware permits.
- Use DuckDB locally for dbt development.
- Keep hosted LLMs optional; core ingestion, search, graph, and comparison must not require paid inference.
- Airflow, Langfuse, and the graph database can be resource-intensive; add them only when their stage is reached.
- Free hosting has quotas, cold starts, and storage limitations. Document them; do not promise production uptime.
- Do not add Kafka, Kubernetes, Terraform, or multiple cloud providers until a measured need justifies them.

## Implementation status

The repository currently contains an early FastAPI paper-catalog starter using SQLite. It has not yet been migrated to PostgreSQL/SQLAlchemy or integrated with the target services. The stack above is the agreed target architecture, not a claim that every component is implemented.

## Delivery sequence

1. Establish local development, Docker Compose, PostgreSQL/pgvector, Neo4j, and CI.
2. Migrate paper catalog persistence from SQLite to PostgreSQL/SQLAlchemy.
3. Implement PDF and metadata ingestion with passage provenance.
4. Add pgvector embeddings, BM25, and CrossEncoder reranking.
5. Add Airflow orchestration and dbt/DuckDB analytical models.
6. Add Neo4j graph persistence and graph APIs.
7. Add LangGraph workflows and MCP tools.
8. Add Ragas/DeepEval evaluation, Langfuse/OpenTelemetry tracing, frontend, and free-tier deployment.

## Data and reliability rules

- Every extracted evidence record retains a source paper and passage reference.
- Unknown values remain unknown; never infer missing study results.
- Keep model calls behind a provider adapter and record model/prompt/schema versions.
- Respect paper licenses and source API terms.
- Never commit secrets, private documents, or unlicensed full-text corpora.
