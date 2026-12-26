# Architecture (initial)

## Design goal

Build an evidence-first application whose core search and structured analysis functions do not depend on a continuously available generative model.

## Initial flow

1. **Sources:** public scholarly metadata APIs and user-provided PDFs where permitted.
2. **Ingestion:** extract metadata, text, headings, and page/section locations.
3. **Normalization:** represent papers and passages using stable internal identifiers.
4. **Retrieval:** combine lexical BM25 ranking with embedding similarity.
5. **Evidence extraction:** optionally use a model to populate typed fields; validate outputs and retain source passage IDs.
6. **Comparison:** use deterministic code for metric normalization and tabular comparisons where possible.
7. **Graph:** connect papers, methods, datasets, metrics, and claims with provenance.
8. **API/UI:** expose search, comparison, and evidence inspection.

## Reliability rules

- Every extracted evidence record should retain a source paper and passage reference.
- Unknown values remain unknown; do not fill gaps by guessing.
- Keep model calls behind an adapter so providers can be swapped.
- Track model name/version, prompt/schema version, and extraction timestamp.
- Evaluate retrieval and evidence grounding on a manually reviewed dataset.
