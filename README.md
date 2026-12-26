# ResearchGraph

**An evidence intelligence platform for exploring, comparing, and auditing academic research.**

ResearchGraph turns a curated collection of academic papers into a searchable, structured evidence system. It combines modern retrieval, agent workflows, knowledge graphs, and data engineering so users can compare methods, datasets, metrics, findings, and limitations—with traceable links to source passages.

> Project status: Early development. The stack is intentionally designed to build skills relevant to Applied AI, AI Engineering, and Data Engineering roles.

## Why ResearchGraph?

A conventional paper chatbot primarily summarizes documents. ResearchGraph aims to make research evidence comparable and inspectable:

- Search papers using hybrid lexical and semantic retrieval with reranking.
- Extract structured evidence and retain source passage provenance.
- Compare methods, datasets, metrics, and reported results across studies.
- Explore relationships through a graph database.
- Use bounded, tool-driven agent workflows for multi-step research questions.
- Evaluate retrieval, extraction, citations, and agent behavior with repeatable tests.

## Technology stack

| Layer | Technology | Why it is here |
|---|---|---|
| Frontend | Next.js, React, TypeScript | Full-stack web development and typed UI |
| API | Python, FastAPI, Pydantic | Typed APIs and backend engineering |
| Operational database | PostgreSQL + SQLAlchemy | Relational modeling and production-style persistence |
| Vector search | pgvector | Store embeddings beside paper metadata |
| Graph database | Neo4j Community Edition | Model paper, method, dataset, metric, and claim relationships |
| Document processing | PyMuPDF | PDF parsing with page-level provenance |
| Embeddings and reranking | Sentence Transformers (BGE/E5 family), CrossEncoder reranker | Semantic retrieval and relevance ranking |
| Lexical retrieval | BM25 | Exact terminology and keyword search |
| Agent orchestration | LangGraph | Stateful workflows, tool calling, routing, and human review |
| Tool interoperability | Model Context Protocol (MCP) | Expose research search and graph functions as reusable tools |
| Data pipelines | Apache Airflow | Schedule and monitor ingestion and refresh workflows |
| Analytics transformations | dbt Core + DuckDB | Build tested, documented analytical models locally |
| Evaluation | pytest, Ragas, DeepEval | Retrieval, grounding, and workflow regression tests |
| Observability | Langfuse + OpenTelemetry | Trace agent steps, latency, and model interactions |
| Packaging and CI | Docker Compose, GitHub Actions | Reproducible local services and automated checks |

The stack is modular. We will implement it in stages rather than install and operate every component on day one.

## Free-first development

The project budget is **$0**. We will use open-source software, local development, public metadata APIs, and free service tiers only where their limits are acceptable.

- Run PostgreSQL/pgvector, Neo4j, and supporting services locally with Docker Compose.
- Use open-source embedding and reranking models locally; model size will be chosen to fit available hardware.
- Use dbt Core + DuckDB locally for analytical transformations.
- Keep generative-model integrations optional and provider-independent. No paid API key is required for core functionality.
- Use GitHub Actions and free hosting tiers within their published quotas. A free tier is not an uptime or capacity guarantee.

## Build strategy

1. **Foundation:** Next.js frontend, FastAPI API, PostgreSQL schema, Docker Compose, and CI.
2. **Ingestion:** scholarly metadata, permitted PDFs, parsing, normalization, and Airflow orchestration.
3. **Retrieval:** BM25, embeddings in pgvector, and CrossEncoder reranking.
4. **Evidence intelligence:** structured extraction with passage provenance and dbt analytical models.
5. **Graph and agents:** Neo4j relationships, LangGraph workflows, and an MCP server.
6. **Quality and operations:** Ragas/DeepEval tests, Langfuse/OpenTelemetry traces, and deployment.

## Repository layout

```text
ResearchGraph/
├── backend/
│   ├── app/
│   │   ├── api/
│   │   ├── ingestion/
│   │   ├── retrieval/
│   │   ├── extraction/
│   │   ├── graph/
│   │   └── services/
│   ├── tests/
│   └── requirements.txt
├── frontend/
├── data/
├── analytics/
├── pipelines/
├── evaluation/
├── docs/
└── .github/
```

## Engineering principles

1. **Evidence first:** distinguish source-backed evidence from generated interpretation.
2. **Traceability:** every extracted claim links to a paper and source passage.
3. **Measured quality:** version datasets and evaluate retrieval, extraction, and agent behavior.
4. **Graceful degradation:** search and comparisons work without a generative model.
5. **Reproducibility:** use containers, automated tests, documented schemas, and repeatable pipelines.
6. **Cost discipline:** no paid service is a hard dependency.

## Data and responsible use

Start with a small, curated paper collection. Respect each paper's license and hosting terms. Do not commit copyrighted full-text PDFs, API keys, credentials, personal data, or large generated datasets. Store source identifiers, URLs, and permitted metadata.

ResearchGraph is a research exploration aid, not a substitute for reading original studies or conducting a formal systematic review. Verify conclusions against cited source material.

## License

MIT License
