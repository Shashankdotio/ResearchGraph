# Contributing to ResearchGraph

ResearchGraph is being developed by two collaborators. The goal is to keep changes small, reviewable, and reproducible.

## Workflow

1. Pull the latest `main`.
2. Create a focused branch: `feat/<short-name>`, `fix/<short-name>`, or `docs/<short-name>`.
3. Make one logical change per pull request.
4. Add or update tests where behavior changes.
5. Open a pull request against `main` and request a review from the other collaborator.
6. Merge only after the change is reviewed and relevant checks pass.

Avoid committing directly to `main` once both collaborators are actively working.

## Commit messages

Use concise imperative messages, for example:

- `docs: define initial project scope`
- `feat: add paper metadata schema`
- `test: cover PDF text extraction`
- `fix: handle empty retrieval results`

## Engineering expectations

- Keep API contracts and data schemas documented.
- Make source provenance explicit for extracted evidence.
- Do not silently invent missing paper metadata or results.
- Keep secrets in local environment variables; never commit them.
- Do not commit paper PDFs or generated indexes unless their distribution and size are explicitly approved.
- Document model/provider requirements and limitations.

## Initial milestones

- [ ] Define paper and passage data models.
- [ ] Implement PDF text extraction and metadata normalization.
- [ ] Build keyword retrieval baseline.
- [ ] Add semantic retrieval and evaluate hybrid search.
- [ ] Store extracted evidence with source references.
- [ ] Build paper/method/dataset relationship graph.
- [ ] Add a manually reviewed evaluation set.
- [ ] Implement API and interactive frontend.
