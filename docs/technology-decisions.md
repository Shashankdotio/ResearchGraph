# Technology decisions

| Technology | Role in ResearchGraph | Skills demonstrated |
|---|---|---|
| Next.js + TypeScript | Research workspace UI | Modern React and typed frontend engineering |
| FastAPI + Pydantic | Typed service API | API design and validation |
| PostgreSQL + SQLAlchemy | Durable relational records | SQL, schema design, migrations, transactions |
| pgvector | Embedding storage and vector search | Vector search integrated with operational data |
| Neo4j | Relationships among papers, claims, methods, datasets, metrics | Cypher and graph modeling |
| BM25 + Sentence Transformers | Lexical and semantic retrieval | Information retrieval |
| CrossEncoder reranker | Reorder retrieved candidates | Retrieval optimization |
| LangGraph | Stateful research workflows | Agent orchestration and tool use |
| MCP | Standardized research tools | Interoperable tool interfaces |
| Airflow | Scheduled ingestion and refresh workflows | Data pipeline orchestration |
| dbt Core + DuckDB | Analytical models and quality tests | Analytics engineering |
| Ragas + DeepEval | Retrieval and answer-quality evaluation | LLM evaluation |
| Langfuse + OpenTelemetry | Traces, latency, workflow inspection | AI observability |
| Docker Compose + GitHub Actions | Reproducible services and CI | DevOps and automation |

## Scope controls

- No paid model API is required for core functionality.
- Do not add Kubernetes, Kafka, Terraform, or multiple cloud providers without a demonstrated need.
- Run heavy services only while developing the feature that needs them.
- Prefer deterministic code for calculations, deduplication, and comparisons.
- Keep source provenance attached to extracted evidence.
- Benchmark embedding and reranking models on available hardware before selecting a large model.
