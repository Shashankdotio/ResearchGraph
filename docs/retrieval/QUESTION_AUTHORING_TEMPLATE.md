# Question authoring template

The rules are in [RETRIEVAL_BENCHMARK_DESIGN.md](RETRIEVAL_BENCHMARK_DESIGN.md), under Questions. This file gives the draft format and does not replace them.

## Where drafts go

Drafts are private because they name required papers:

    data/processed/benchmark/v1/dev/question_drafts.json

This path is ignored by Git. Never copy a draft file, a paper-to-split allocation or a test question into a public directory.

## Draft format

```json
{
  "split": "dev",
  "status": "draft",
  "questions": [
    {
      "question_id": "dev-qNN",
      "question_version": "1",
      "question_type": "factual | method | result | comparison | mismatch",
      "question": "",
      "required_paper_ids": [],
      "source_notes": [{"paper_id": "XX", "location": "page and section", "evidence_note": "what the text there says"}],
      "cautions": [],
      "source_material_needed": "what must be read before this can be written",
      "question_writer": null,
      "question_reviewer": null
    }
  ]
}
```

| Field | Rule |
|---|---|
| `question` | Leave empty when the paper has not been read. |
| `required_paper_ids` | Every paper a complete answer must draw on. |
| `source_notes` | One or more per required paper: where to check, and a short note of what the text says there. It is not a relevance judgment and annotators must not see it. |
| `cautions` | Evidence restrictions from CORPUS_SELECTION that apply to the question. |
| `source_material_needed` | Required when `question` is empty, otherwise `null`. |
| `question_writer`, `question_reviewer` | `null` until each person has done their part. They must differ. |

## Question types

| Type | Development slots | Required papers |
|---|---|---|
| `factual` | 5 | exactly 1 |
| `method` | 5 | 1 or more |
| `result` | 4 | 1 or more |
| `comparison` | 4 | 2 or more |
| `mismatch` | 2 | 1 or more; wording differs from the paper's own terms |

## Writing rules

- Write from the paper's text, never from system output.
- Use your own words.
- Make the question understandable without knowing which paper it came from.
- Ask only what the kept prose can answer. Table cells, captions and figures are not in the corpus.
- For a background paper, ask what the authors reported, not what is true.

## Check

From `backend/`:

    python -m benchmark.prepare check-drafts --split dev [--drafts FILE] [--sources DIR]

`DIR` holds the extracted text of each paper as `<paper_id>.txt`. With it, the command reports questions that share six or more consecutive words with a paper. It prints question IDs only.

Passing the check does not show that a question is answerable, well worded or correctly scoped. That is the review.
