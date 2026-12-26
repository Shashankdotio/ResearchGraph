# ResearchGraph

**Research evidence intelligence for comparing and investigating academic research.**

ResearchGraph is an AI-assisted platform for exploring a focused collection of academic papers. It combines hybrid retrieval, structured evidence extraction, and knowledge-graph exploration to help users compare methods, datasets, evaluation metrics, findings, and limitations—with traceable links back to source passages.

> Project status: Early development. Features and architecture may change as we validate the research workflow.

## Why ResearchGraph?

A conventional paper chatbot primarily summarizes documents. ResearchGraph aims to make research evidence comparable and inspectable:

- Search across a curated paper collection with keyword and semantic retrieval.
- Trace extracted findings to the paper passages that support them.
- Compare methods, datasets, metrics, and reported results across studies.
- Explore relationships between papers, methods, datasets, and claims.
- Evaluate retrieval and extraction quality instead of relying on subjective demos.

## Planned architecture

| Area | Initial approach |
|---|---|
| Frontend | React, TypeScript |
| API | Python, FastAPI |
| PDF parsing | PyMuPDF |
| Keyword retrieval | BM25 |
| Semantic retrieval | Sentence Transformers + FAISS |
| Structured storage | SQLite initially |
| Relationship graph | NetworkX initially |
| Evaluation | pytest + curated, manually checked test set |
| Generative model | Provider-independent adapter; optional, bounded usage |

The architecture is intentionally modular. Core ingestion, search, metadata, and graph functionality should remain useful even when a hosted LLM is unavailable.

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
│   └── README.md
├── evaluation/
├── docs/
├── .github/
│   └── ISSUE_TEMPLATE/
├── .gitignore
├── CONTRIBUTING.md
└── README.md
```

## Development principles

1. **Evidence first:** Generated statements must be distinguishable from source-backed evidence.
2. **Traceability:** Store source paper identifiers and passage locations with extracted data.
3. **Measured quality:** Evaluate retrieval, extraction, and citation support with a versioned test set.
4. **Graceful degradation:** Search and structured comparisons should work without a generative model.
5. **Reproducibility:** Keep ingestion and evaluation steps documented and repeatable.

## Getting started

Implementation is being added incrementally. See [CONTRIBUTING.md](CONTRIBUTING.md) for the collaboration workflow and planned milestones.

## Data and responsible use

The initial demo will use a small, curated collection of papers and public metadata. Respect each paper's license and hosting terms. Do not commit copyrighted full-text PDFs, API keys, credentials, personal data, or large generated datasets. Store source URLs, identifiers, and permitted metadata instead.

ResearchGraph is a research exploration aid, not a substitute for reading original studies or conducting a formal systematic review. Users should verify conclusions against cited source material.

## License

The project license will be selected before public reuse is encouraged.
