# Retrieval benchmark design

**Status: design agreed by both developers. The benchmark code is implemented and tested on synthetic data only.** No corpus is frozen, no question set or label file exists, and there are no benchmark results. See [Implementation status](#implementation-status-2026-12-30). The methodology is frozen once this version passes review.

## Confirmed decisions

- Targets: about 20 development questions and 30 held-out test questions.
- Primary comparative reporting needs at least 20 eligible test questions **and** at least 10 independent target-paper clusters.
- Saumya and Shashank each annotate the pooled passages independently, then compare, adjudicate and freeze.
- Agreement is linear weighted Cohen's kappa on the original independent annotations.
- Public GitHub may hold methodology, implementation, non-sensitive metadata, stable passage IDs and approved development question text. It never holds passage text, private annotations, test labels or test-run outputs. Adjudicated development labels and run outputs stay private until final evaluation is complete and may be published afterwards.
- Performance is reported separately for the M5 MacBook Air (16 GB, primary) and Shashank's M2 machine (secondary).
- Future commercialization stays possible.
- Free and open-source tools only; no paid APIs or services, including for labelling.

## Goal

Compare passage retrieval systems on academic papers, reproducibly and on the same inputs.

## Current state

This section describes the repository before the benchmark code was written.

- 5 questions in `backend/evaluation/retrieval_dataset.json`.
- Labels are database auto-increment chunk IDs, which do not survive re-ingestion.
- The corpus is not versioned.
- `evaluate_retrieval.py` overwrites `retrieval_results.json`.
- The script uses 100 candidates; the API default is 20.
- Metrics are Recall@5, MRR@10 and nDCG@10 with binary relevance.

The new benchmark lives beside the old one. Existing scripts and datasets stay unchanged.

## Systems

| ID | System | Role |
|---|---|---|
| `bm25` | BM25 | Lexical baseline |
| `bge` | BGE-small-en-v1.5 | Dense baseline |
| `bm25_bge` | BM25 + BGE, RRF | Current production first stage |
| `splade` | SPLADE (Granite sparse, in memory) | Sparse learned |
| `bge_splade` | BGE + SPLADE, RRF | Candidate hybrid |
| `<system>+ce` | Any of the above, then CrossEncoder | Reported in a separate table |

A three-way fusion (`bm25_bge_splade`) is optional and only run if declared before the test run.

## Corpus

### Composition

- 15–20 papers in 3–4 related topic clusters, so that several papers compete for the same question.
- Include near-miss papers that share vocabulary but answer different questions.
- Select papers without looking at any system's output.

### Rights

- Because the project may be commercialized, limit version 1 to papers under CC BY or CC0. Exclude non-commercial licenses. This is a planning rule, not legal advice.
- Record license, license URL, source URL, retrieval date and rights-review status for each paper. A paper enters a frozen corpus only when its review status is `approved`.
- The curation and rights-review code is on `feat/openalex-open-access-discovery`, not on this branch.

### Public and local artifacts

| Artifact | Location | Public |
|---|---|---|
| `manifest.json` | `backend/evaluation/benchmark/corpus/v1/` | Yes |
| `passages.metadata.jsonl` | `backend/evaluation/benchmark/corpus/v1/` | Yes |
| `dev.questions.json` (approved development question text and public metadata only) | `backend/evaluation/benchmark/questions/v1/` | Yes |
| `private_hashes.json` (versions and SHA-256 of local artifacts) | `backend/evaluation/benchmark/corpus/v1/` | Yes |
| PDFs and `passages.text.jsonl` | `data/processed/benchmark/v1/` | **No** |
| Each annotator's original annotations, evidence quotes, notes | `data/processed/benchmark/v1/annotations/` | **No**, never |
| Development labels: judgments, evidence groups, paper lists, scoring status | `data/processed/benchmark/v1/dev/` | **No** until final evaluation is complete |
| Test questions | `data/processed/benchmark/v1/test/` | **No** |
| Test labels | `data/processed/benchmark/v1/test/` | **No**, never |
| Development run outputs | `data/processed/benchmark/v1/runs/dev/` | **No** until final evaluation is complete |
| Test run outputs | `data/processed/benchmark/v1/runs/test/` | **No**, never |

`data/processed/` is already ignored by `.gitignore` on this branch and on `feat/openalex-open-access-discovery`. Ignored files are not backed up by Git and `git clean -x` deletes them, so each developer keeps a separate backup.

**Public metadata** is the corpus manifest, passage metadata, artifact hashes and approved development question text. **Private benchmark annotations** are everything that says which passages or papers are relevant to a question: grades, evidence groups, `required_paper_ids`, `positive_paper_ids`, rationales, quotes, scoring status and any output derived from them. Final evaluation is complete when the official test runs have been scored and their results frozen.

The two developers exchange private files through a private channel, never through public Git.

The paths are proposals; none of these directories or files is being created now.

### Manifest and passage metadata

`manifest.json`, one entry per paper:

| Field | Note |
|---|---|
| `paper_id`, `title` | |
| `doi`, `openalex_id` | At least one |
| `license_id`, `license_url` | For example `CC-BY-4.0` |
| `source_url`, `retrieval_date` | ISO 8601 date |
| `pdf_sha256`, `page_count` | |
| `rights_review_status` | `pending`, `approved` or `rejected` |
| `rights_reviewer`, `rights_review_date` | |
| `license_evidence_source` | Where the license was confirmed, not only what metadata reported |

`passages.metadata.jsonl`, one line per passage and **no text**: `passage_id`, `paper_id`, `document_sha256`, `page_number`, `char_start`, `char_end`, `text_sha256`.

`passages.text.jsonl`, local only: `passage_id`, `text`.

### Freezing

A corpus version is immutable. It records:

- the manifest and passage metadata above
- extraction settings: PyMuPDF version, extractor and chunker Git commit, `max_chars=1200`, `overlap=150`
- `corpus_hash`: SHA-256 of `passages.metadata.jsonl`, lines sorted by `passage_id`. It covers the text through `text_sha256`.

All systems read the frozen passages, not the live database. Before a run, the loader must check every local text against its `text_sha256` and stop on any mismatch. Each developer can regenerate the text from the same PDFs with the pinned versions and confirm the hashes, so text need not pass through Git. Any change creates a new corpus version.

## Stable passage identifiers

```text
passage_id = <document_sha256>:p<page_number>:c<char_start>-<char_end>
```

| Element | Definition (matches the current extractor and chunker) |
|---|---|
| `document_sha256` | SHA-256 of the PDF bytes, 64 lowercase hex characters, never shortened in stored data. Already stored in `paper_documents.sha256`. |
| `page_number` | 1-based position of the page in the PDF file, not the printed page label |
| Page text | `page.get_text("text").strip()` from PyMuPDF |
| Unicode normalization | **None.** Text is used as extracted. Adding any normalization changes offsets or hashes and needs a new corpus version. |
| Offset unit | Unicode code points (Python string indices), not bytes or tokens |
| `char_start`, `char_end` | Half-open `[start, end)` into the page text |
| Passage text | `page_text[start:end].strip()`, so it can be shorter than `end - start` |
| `text_sha256` | SHA-256 of the UTF-8 encoding of the passage text |
| Versions | PyMuPDF version and extractor/chunker commit, stored with the corpus version |

Existing IDs are never changed silently. Any change to extraction, normalization or chunking produces a new corpus version.

| Case | Handling |
|---|---|
| Identical text in two places (headers, repeated abstract) | Different IDs. Same `text_sha256` marks them as duplicates. Duplicates in different papers always stay in separate evidence groups. |
| Overlapping neighbouring chunks (150 characters by default) | Different IDs. See evidence groups below. |
| Same paper with different PDF bytes | Different IDs. The frozen corpus keeps exactly one PDF per paper. |
| Extraction or chunking changes | Offsets may move, so it is a new corpus version. Labels are migrated by matching evidence text, then re-reviewed. |

### Evidence groups

Overlapping or duplicate passages can hold the same evidence. Groups stop repeated **complete** evidence from earning credit twice. Partial (grade-1) evidence is not grouped, so repeats of it count separately.

- Both annotators grade passages independently first. Evidence groups are then assigned jointly during adjudication.
- Passages share an `evidence_group` only when each member, read on its own, gives the same complete evidence. A complete piece of evidence is one that earns grade 2.
- So a group with more than one member contains only grade-2 passages. Every grade-1 passage is in a group of its own.
- Never group an incomplete passage with a complete one because they overlap or share a topic.
- Passages that add distinct evidence get different groups, even if they overlap.
- A group belongs to exactly one paper. Identical or duplicated evidence in different papers forms separate groups.
- Each group has one relevance grade: the maximum adjudicated grade among its members. Under these rules all members have that grade.
- A group counts only once, at the rank of its first retrieved member. Later members score zero but keep their rank positions.
- Recall (including the grade-2 variant), DCG, ideal DCG and paper coverage all use the group grade.

#### Grouping disagreements

1. Both annotators discuss the disagreement jointly.
2. If it remains unresolved, ask a third independent reviewer, under the same conditions as for grade disagreements.
3. If it is still unresolved, set the question's `grouping_status` to `unresolved` and record the affected passage IDs. The question is not eligible for primary scoring.

Never force an uncertain grouping decision.

Every positive label has an evidence group, except where grouping is unresolved. Annotators may record the exact evidence text to make labels reviewable and help migration, but quotes and notes containing source text stay local.

## Questions

About 50 questions, with this target mix:

| Type | Count | Example of intent |
|---|---|---|
| Factual, single passage | 12 | A specific definition or value |
| Method or explanation | 12 | How or why something works |
| Result or metric | 10 | Reported performance under a condition |
| Multi-paper comparison | 10 | Evidence needed from two or more papers |
| Vocabulary mismatch | 6 | Wording that differs from the papers |

Rules:

- Write questions from the papers, not from system output.
- Do not copy passage wording, which favours lexical systems.
- Each question must be understandable on its own.
- Every question needs at least one grade-2 passage. Unanswerable questions are out of scope for version 1.
- Each question lists `required_paper_ids`: the papers a complete answer must draw on.
- A question needs at least one adjudicated grade-2 evidence group for every required paper. Without it, the question is excluded from primary scoring and the reason is recorded.
- Never change required papers silently after seeing system output. A change goes through question review and creates a new benchmark version. For test questions, see Revising test questions.
- The 8 existing questions (5 on this branch, 3 more in the stash) may seed the development split only, after relabelling. The 5 questions on this branch and their old chunk-ID labels are already public in Git; only the new labels can be kept private.

### Question review

1. One developer drafts the question.
2. The other developer reviews it independently.
3. Both confirm the wording, that the corpus can answer it, the required papers and the split assignment.
4. The wording and `required_paper_ids` are frozen, with a `question_version`, before any retrieval pooling.

## Relevance labels

### Grades

| Grade | Meaning | Test |
|---|---|---|
| 2 | Highly relevant | The passage alone answers the question, or supplies one complete required part of it. |
| 1 | Partially relevant | Useful supporting evidence, but incomplete or indirect. |
| 0 | Not relevant | Does not help answer it, including passages that only share the topic or terms. |

### Guidelines

- Judge only what the passage says, not what the rest of the paper says.
- References, headers and tables of contents are grade 0 unless they answer the question.
- A passage cut off mid-sentence is graded on the information that survives.
- Add an explanation for every grade 1 and for any hard case.

### Process

Saumya and Shashank both annotate. The same process runs for the development pool first and the test pool later.

1. Draft, review and freeze the question (see Question review).
2. **Pooling:** run the systems with the `standard` profile (100 candidates per retriever/list; see Candidate depth). Take the union of the top 20 from every first-stage system, including SPLADE, and from each reranked variant, plus any passages the question writer identified. The pool depth (20) is not the candidate depth (100).
3. Shuffle the pool and remove system names, ranks and scores.
4. **Both annotators grade every pooled passage independently**, each in a separate local file, without seeing the other's grades.
5. After both submit, freeze and hash both original annotation files. Then compute **linear weighted Cohen's kappa** on those original grades, before any discussion, adjudication or reconciliation, separately for development and test. Report the 3×3 agreement table with it.
6. Resolve every disagreement as described below. Never change or delete the original independent grades.
7. Jointly assign evidence groups to the positive judgments (see Grouping disagreements).
8. Validate, record each question's primary scoring status, then freeze the labels as a version and record its hash.

#### Annotation storage

- Each developer's original annotations are stored in their own file under `annotations/`, with annotator, split, label version, `question_id`, `question_version`, `passage_id` and grade.
- Final agreed or adjudicated labels are stored separately, in the label file for that split (see Dataset schema).
- Original files are never edited or overwritten with final labels. Supplementary judging adds new files.
- Independent means graded without seeing the other developer's grades. Both will already have discussed the question itself during question review.

#### Disagreements

1. Both annotators discuss the disagreement jointly.
2. If it remains unresolved, ask a third independent reviewer, if one is available. That reviewer must not have built the systems being compared or see their ranks or scores.
3. If no reviewer is available, mark the judgment `unresolved`.

Never silently select one annotator's grade.

An unresolved judgment is never treated as grade 0, and unresolved passages are never removed from retrieval rankings. See Primary scored set.

#### Primary scored set

A question is **eligible** if it is in the primary scored set. It is excluded, for every system and both profiles, if any of these applies:

| Reason code | Condition |
|---|---|
| `unresolved_judgment` | Any judgment in the question's evaluation pool is unresolved |
| `missing_required_evidence` | A required paper has no adjudicated grade-2 evidence group (where grouping is unresolved, an ungrouped grade-2 passage satisfies this check) |
| `unresolved_grouping` | Evidence grouping is still unresolved |

- The evaluation pool is every passage judged for that question in the label version, including later supplementary judgments.
- Record every applicable reason with the affected passage or paper IDs.
- Keep the question, its original rankings, its annotations and its unresolved records for audit. Nothing is deleted or rewritten.
- An excluded question returns once every applicable reason is cleared. This creates a new label version, and all systems are rescored.
- Report the number of eligible and excluded questions for each split. Do not add or swap questions after seeing system output to make up the number.

#### Relevant evidence in non-required papers

Any paper in the corpus may appear as a distractor, including a required paper of the other split. If a pooled passage from a non-required paper is genuinely relevant, grade it like any other.

- It is an ordinary judgment with its own paper-specific evidence group, and counts in Recall, DCG, MRR and ideal DCG.
- The paper appears in `positive_paper_ids` but not in `required_paper_ids`. That difference is how such evidence is identified.
- It does not count toward `paper_coverage@10` or `all_papers_found@10`.
- It changes neither the question's required papers nor its split.
- These labels can point to evidence in test-target papers, so development labels stay private like test labels. Developers still see them locally while tuning; reports state this limitation.
- If it suggests the paper should be required, send the question to review. Any change creates a new benchmark version and must still satisfy the split rules.

Both annotators also build the systems, so they see the test questions during annotation. They must not use that knowledge to change any system, and reports should state this limitation.

A system added later may retrieve unjudged passages. Report `judged@10` for every system. If any are unjudged, both annotators judge them, create a new label version and rescore all systems. Unjudged passages are never silently treated as final negatives.

## Splits

Targets: **about 20 development and 30 test**. The larger test set gives a steadier final comparison. See Minimum test set for what a smaller eligible set allows.

### Preventing leakage

- The split is based on each question's required (target) papers, listed in `required_paper_ids`. A paper is a required paper in one split only.
- All required papers of a multi-paper question must belong to the same split.
- Both splits search the whole corpus. A paper may therefore appear as a distractor in questions belonging to the other split.
- Stratify question types across splits.
- Keep paraphrases and variants of a question in the same split.
- **The test set must not be used for model selection, prompt tuning, candidate-depth tuning, RRF tuning or any other retrieval tuning.** All of that uses development only.
- Freeze and commit every system configuration **before** any system is run on a test question, including for pooling.
- Run test retrieval once per benchmark version, pool and judge those outputs, then score.
- If a configuration changes after test outputs or results have been seen, label the run `exploratory` or write new test questions.
- Do not fine-tune on these questions or labels.

### Keeping labels private

- Approved development question text may be public.
- Development relevance labels, evidence annotations and run outputs stay private until final evaluation is complete. After that, adjudicated development labels and run outputs may be published, without source text, individual annotations, notes or rationales. Released development labels also omit every judgment on a passage from a test-target paper, and that paper's ID, so they do not expose test-target evidence. Published development labels therefore may not reproduce development scores exactly.
- Test questions stay private. This design does not provide for publishing them.
- Test labels, individual annotations and test-run outputs stay private, including after final evaluation.
- Rankings with per-question metrics or exclusion details can reveal labels.
- The public repository may record versions and SHA-256 hashes of private artifacts (`private_hashes.json`), which later shows they were not changed.

The split is not secret from the people who write it, and the pretrained models may have seen these papers. State both limits in reports.

### Revising test questions

Once any retrieval output has been seen for a test question, including during pooling, a change to its wording, meaning or `required_paper_ids` invalidates the affected official test result.

- Mark every result and comparison that includes the question `exploratory`, for all systems.
- Create a new benchmark and question version for any later official evaluation.
- Preserve the original question, its labels, rankings and results for audit. Never overwrite them.

### Freeze before the final held-out evaluation

Test labels are built from retrieval output, so the test split has two stages. Retrieval runs on test questions to build the pool; the **final held-out evaluation** is the scoring of those stored rankings.

| Freeze and version | Before test retrieval and pooling | Before final scoring |
|---|---|---|
| Corpus and corpus manifest | Yes | Unchanged |
| Question wording and required-paper assignments | Yes | Unchanged |
| Evidence-group definition rules | Yes | Unchanged |
| Retrieval configurations and evaluation metrics | Yes | Unchanged |
| Original independent annotations | | Yes |
| Evidence-group assignments | | Yes |
| Relevance grades and adjudicated labels | | Yes |
| Benchmark, question-set, annotation and label versions | Those that exist | All |

All frozen systems and both profiles run on the test questions in the first stage. Any supplementary judgments, including those for `api_parity`, are completed before labels are frozen. Record each frozen artifact's version and SHA-256.

## Fair comparison

Every system in one comparison must use the same:

- corpus version and passage text
- question and label versions
- primary scored question set
- candidate depth
- tie-break rule: score descending, then `passage_id` ascending
- metric code
- hardware, for latency and memory

Model-specific preprocessing is allowed where the model requires it (the BGE query prefix, SPLADE `encode_query`), and is recorded.

### Candidate depth

Two named profiles. Never mix them in the same results table:

| Profile | Each retriever | Fusion input | Reranker input | Purpose |
|---|---|---|---|---|
| `standard` | 100 | 100 per list | 100 | Main comparison and primary judgment pooling |
| `api_parity` | 20 | 20 per list | 20 | Separately reported comparison: what users get with API defaults |

`standard` is the primary judgment-pooling profile. `api_parity` is run and reported separately and does not form the primary pool. If it returns unjudged passages, report `judged@10`, annotate them by the same process, create a new label version and rescore both profiles.

RRF uses `k = 60`, as in the current code. BM25 currently drops passages scoring zero or less; keep that and record the returned count.

Run `bge` as exact cosine search. The current pgvector query has no vector index in the migrations reviewed, so results should match; verify this once by comparing rankings.

## Metrics

Computed from passage rankings per question, then averaged over the questions in the primary scored set. Every system uses the same set, and rankings are scored exactly as retrieved.

| Metric | Definition | Status |
|---|---|---|
| Recall@10 | Relevant groups (group grade ≥ 1) in the top 10, divided by all judged relevant groups | **Primary** |
| Recall@20 | Same at 20 | Secondary |
| nDCG@10 | Gain `2^grade − 1`, discount `log2(rank + 1)` | Secondary |
| MRR@10 | Reciprocal rank of the first passage with grade ≥ 1 | Secondary |
| Recall@10, grade 2 only | Strict variant | Diagnostic |
| judged@10 | Share of the top 10 that has a judgment | Validity check |

Recall@10 cannot reach 1.0 when a question has more than 10 relevant groups. Report how many questions do.

**Recall here is pooled recall.** It is measured against the judged evidence groups in the benchmark. Pooling does not guarantee that every relevant passage in the corpus has been judged, so these figures are not exhaustive corpus-wide recall and should be reported as pooled recall.

### Paper diversity and coverage

Two different paper lists are kept:

| Field | Meaning |
|---|---|
| `required_paper_ids` | Papers a complete answer needs. Set by the question writer, confirmed by question review and frozen before pooling. |
| `positive_paper_ids` | Derived: papers with any adjudicated grade 1 or 2 passage |

| Metric | Definition |
|---|---|
| distinct_papers@10 | Number of different papers in the top 10 |
| paper_coverage@10 | Share of **required** papers with a member of one of their grade-2 evidence groups in the top 10 |
| all_papers_found@10 | 1 if every required paper is covered, else 0 |

Report the last two mainly for multi-paper questions. Diversity alone is not quality: ten irrelevant papers score high on `distinct_papers@10`.

### Minimum test set

| Test set | What may be reported |
|---|---|
| At least 20 eligible questions **and** at least 10 target-paper clusters | Primary comparative results |
| At least 20 eligible questions but fewer than 10 clusters | Descriptive results only, marked `exploratory` |
| 10–19 eligible questions | Descriptive results only, marked `exploratory` |
| Fewer than 10 eligible questions | No primary comparison |

Target-paper clusters are defined under Uncertainty and counted over eligible test questions. A result below the primary tier has `status` `exploratory`. Always report the number of eligible questions, excluded questions and clusters. These thresholds are project reporting rules, not universal statistical guarantees: meeting them does not by itself make a difference reliable.

### Uncertainty

- Show per-question results, and compare systems with paired differences over the primary scored set.
- Questions about the same paper are not independent. Group eligible questions into target-paper clusters: questions that share any required paper, directly or through a chain of multi-paper questions, form one cluster.
- Report a 95% bootstrap interval that resamples whole clusters, keeping each system's scores paired. Report the number of clusters and their sizes.
- Run the paired randomization test for the primary comparisons, declared in advance, by swapping systems for whole clusters.
- With few clusters these methods are themselves unreliable. Say so, and do not claim that small differences are established.

## Performance measurements

| Measure | How |
|---|---|
| Model load time | Fresh process, weights already cached; download time excluded |
| Corpus encoding time | Total and passages per second |
| Query latency | Warm, one query at a time; split into encode, search, fuse, rerank and total; p50 and p95 over all questions, 5 repeats after a warm-up |
| RAM | Peak resident memory per system in its own process; MPS or CUDA memory reported separately |
| Index size | Bytes of the saved index, plus non-zeros per passage (mean, p95, max) for sparse systems |

Latency from Colab and a laptop, or from in-memory search and PostgreSQL, must not be compared.

### Reference environments

| Role | Machine |
|---|---|
| Primary reference | M5 MacBook Air, 16 GB unified memory |
| Secondary reference | Shashank's M2 machine (memory and model recorded when benchmarking) |

Report the two environments in separate tables. Never combine their performance results into one comparison or average. For every run, record the exact chip, model identifier, memory, OS version, device, Python version and package versions.

## Run outputs

Proposed as `runs/<split>/<UTC timestamp>_<system>_<profile>/results.json` under `data/processed/benchmark/v1/`. Run directories are never overwritten. The runner must fail if one exists.

## Git safety

- Never stage passage text, individual annotations, test questions, test labels or test-run outputs.
- Never stage development labels or run outputs before final evaluation is complete.
- Stage with explicit file paths. Do not use `git add .` or `git add -A`, and never `git add -f` anything under `data/processed/`.
- Check `git status` and `git diff --cached --name-only` before every commit.
- Text committed by mistake remains in history after deletion. Stop and tell the other developer before pushing.

## Dataset schema

| File | Fields | Visibility |
|---|---|---|
| `dev.questions.json` | Versions, `question_id`, `question_version`, `question`, `question_type` | Public |
| Original annotation files | See Annotation storage | Private, never published |
| Development labels | The full record below | Private until final evaluation is complete |
| Test questions and labels | The full record below | Private |

The full record holds the final labels, one file per split. Its `annotations` entries are copies for validation; the original annotation files remain the record.

```json
{
  "benchmark_version": "string",
  "corpus_version": "string",
  "corpus_hash": "sha256",
  "question_set_version": "string",
  "annotation_version": "string",
  "label_version": "string",
  "split": "dev | test",
  "questions": [
    {
      "question_id": "string, unique and never reused",
      "question_version": "string",
      "question": "string",
      "question_type": "factual | method | result | comparison | mismatch",
      "question_writer": "string",
      "question_reviewer": "string, not the writer",
      "required_paper_ids": ["string"],
      "positive_paper_ids": ["string, derived"],
      "primary_scoring": {
        "status": "included | excluded, derived",
        "reasons": ["unresolved_judgment | missing_required_evidence | unresolved_grouping"],
        "unresolved_passage_ids": ["string"],
        "missing_paper_ids": ["string"],
        "ungrouped_passage_ids": ["string"]
      },
      "grouping_status": "joint | third_reviewer | unresolved",
      "judgments": [
        {
          "passage_id": "string",
          "annotations": [
            {"annotator": "saumya", "grade": 0},
            {"annotator": "shashank", "grade": 0}
          ],
          "resolution_status": "agreed | joint | third_reviewer | unresolved",
          "adjudicated_grade": "0 | 1 | 2 | null",
          "adjudicator": "string or null",
          "disagreement_rationale": "string or null, no copied passage text",
          "evidence_group": "string unique within the question; null if the grade is 0 or null, or grouping is unresolved"
        }
      ]
    }
  ]
}
```

Grades are JSON integers: `0`, `1` or `2`. `adjudicated_grade` is `null` only when unresolved.

| `resolution_status` | `annotations` grades | `adjudicated_grade` | `adjudicator` | `disagreement_rationale` |
|---|---|---|---|---|
| `agreed` | Equal | The shared grade | `null` | `null` |
| `joint` | Differ | Grade agreed in discussion | `"joint"` | Required |
| `third_reviewer` | Differ | Reviewer's grade | Reviewer's name | Required |
| `unresolved` | Differ | `null` | `null` | Required: why it is still open |

The two `annotations` entries are the independent records and stay as submitted in every case. A third reviewer's decision goes in the adjudication fields, not in `annotations`. These records have no evidence quote field. Quotes and free-form notes live in local annotation files keyed by `question_id`, `passage_id` and annotator.

Validation should check:

- every `passage_id` exists in the corpus version
- every judgment has two independent grades and a `resolution_status`
- the `annotations` entries match the frozen original annotation files
- the adjudication fields match the status table above
- every resolved judgment has an integer `adjudicated_grade`; an unresolved one has `null` and no evidence group
- positive judgments have an evidence group, except passages listed as ungrouped
- all members of an evidence group come from the same paper
- every group with more than one member contains only grade-2 passages
- `grouping_status` is `unresolved` exactly when `ungrouped_passage_ids` is not empty
- `question_writer` and `question_reviewer` differ
- `primary_scoring` matches the judgments: `excluded` with every applicable reason and ID, otherwise `included` with empty lists
- `required_paper_ids` matches the frozen question version
- `positive_paper_ids` matches the judgments
- public files contain no copied passage text, judgments, evidence groups, paper lists or scoring status

### Illustrative record

**This is invented to show the format. It is not a real paper, passage or relevance judgment.**

```json
{
  "question_id": "EXAMPLE-000",
  "question_version": "1",
  "question": "ILLUSTRATIVE: How do the two example papers differ in evaluation data?",
  "question_type": "comparison",
  "question_writer": "annotator-1",
  "question_reviewer": "annotator-2",
  "required_paper_ids": ["example:paper-a", "example:paper-b"],
  "positive_paper_ids": ["example:paper-a", "example:paper-b"],
  "primary_scoring": {
    "status": "excluded",
    "reasons": ["unresolved_judgment"],
    "unresolved_passage_ids": ["2222222222222222222222222222222222222222222222222222222222222222:p3:c0-100"],
    "missing_paper_ids": [],
    "ungrouped_passage_ids": []
  },
  "grouping_status": "joint",
  "judgments": [
    {
      "passage_id": "0000000000000000000000000000000000000000000000000000000000000000:p1:c0-100",
      "annotations": [
        {"annotator": "annotator-1", "grade": 2},
        {"annotator": "annotator-2", "grade": 1}
      ],
      "resolution_status": "joint",
      "adjudicated_grade": 2,
      "adjudicator": "joint",
      "disagreement_rationale": "ILLUSTRATIVE: agreed the passage gives one complete required part.",
      "evidence_group": "g1"
    },
    {
      "passage_id": "1111111111111111111111111111111111111111111111111111111111111111:p2:c0-100",
      "annotations": [
        {"annotator": "annotator-1", "grade": 2},
        {"annotator": "annotator-2", "grade": 2}
      ],
      "resolution_status": "agreed",
      "adjudicated_grade": 2,
      "adjudicator": null,
      "disagreement_rationale": null,
      "evidence_group": "g2"
    },
    {
      "passage_id": "2222222222222222222222222222222222222222222222222222222222222222:p3:c0-100",
      "annotations": [
        {"annotator": "annotator-1", "grade": 0},
        {"annotator": "annotator-2", "grade": 1}
      ],
      "resolution_status": "unresolved",
      "adjudicated_grade": null,
      "adjudicator": null,
      "disagreement_rationale": "ILLUSTRATIVE: no agreement and no third reviewer yet.",
      "evidence_group": null
    }
  ]
}
```

## Results format

Angle-bracket values are placeholders, not results.

```json
{
  "run_id": "<string>",
  "created_at": "<ISO 8601 UTC>",
  "status": "official | exploratory",
  "benchmark_version": "<string>",
  "corpus_version": "<string>",
  "corpus_hash": "<sha256>",
  "question_set_version": "<string>",
  "annotation_version": "<string>",
  "label_version": "<string>",
  "metrics_version": "<string>",
  "agreement": {"linear_weighted_kappa": "<float>", "judgments": "<int>"},
  "split": "<dev | test>",
  "code": {"git_commit": "<sha>", "dirty": "<boolean>"},
  "system": "<system id>",
  "models": [{"role": "<encoder | reranker>", "id": "<repo>", "revision": "<commit sha>", "license": "<id>"}],
  "retrieval_config": {
    "profile": "<standard | api_parity>",
    "candidate_depth": "<int>",
    "rrf_k": "<int or null>",
    "rerank_depth": "<int or null>",
    "max_seq_length": "<int>",
    "max_active_dims": "<int or null>",
    "batch_size": "<int>",
    "query_prefix": "<string or null>",
    "search_backend": "<string>"
  },
  "metrics": {
    "recall_at_10": "<float>",
    "recall_at_20": "<float>",
    "ndcg_at_10": "<float>",
    "mrr_at_10": "<float>",
    "recall_at_10_grade2": "<float>",
    "judged_at_10": "<float>",
    "distinct_papers_at_10": "<float>",
    "paper_coverage_at_10": "<float>",
    "all_papers_found_at_10": "<float>"
  },
  "scoring": {
    "eligible_questions": "<int>",
    "excluded_question_count": "<int>",
    "target_paper_clusters": "<int>",
    "reporting_tier": "<primary | exploratory | no_primary_comparison, test split only>",
    "unresolved_judgments": "<int>",
    "excluded_questions": [{"question_id": "<string>", "reasons": ["<reason code>"], "unresolved_passage_ids": ["<string>"], "missing_paper_ids": ["<string>"], "ungrouped_passage_ids": ["<string>"]}]
  },
  "latency_ms": {"encode": {"p50": "<float>", "p95": "<float>"}, "search": {}, "fuse": {}, "rerank": {}, "total": {}},
  "model_load_seconds": "<float>",
  "corpus_encode_seconds": "<float>",
  "memory_mb": {"peak_rss": "<float>", "peak_accelerator": "<float or null>"},
  "index": {"size_bytes": "<int>", "passages": "<int>", "nonzeros_mean": "<float or null>", "nonzeros_p95": "<float or null>", "nonzeros_max": "<int or null>", "truncated_passages": "<int>"},
  "environment": {"role": "<primary_reference | secondary_reference | other>", "machine": "<string>", "chip": "<string>", "ram_gb": "<int>", "os": "<string>", "device": "<cpu | mps | cuda>", "python": "<version>", "packages": {"<name>": "<version>"}},
  "per_question": [{"question_id": "<string>", "scored": "<boolean>", "ranking": [{"passage_id": "<string>", "score": "<float>"}], "metrics": "<object, or null if not scored>"}]
}
```

`per_question` includes excluded questions with their original rankings. Storing full rankings allows auditing, and rescoring after a label update without rerunning models.

## Order of work

1. Design agreed.
2. Select papers, review rights and freeze corpus v1.
3. Draft and review questions, assign splits and freeze wording and required papers.
4. Build the runner and validator, with tests on synthetic data.
5. Development: run all systems, pool, annotate, adjudicate and freeze development labels.
6. Tune on development, then freeze and commit every configuration and the metric definitions.
7. Test: run all frozen systems and profiles once, pool, annotate, adjudicate and freeze groups and labels.
8. Final held-out evaluation: score the stored test rankings and compare.
9. Publish only what Keeping labels private allows.

## Implementation status (2026-12-30)

This section records what the code does. It does not change the methodology above.

### Built

| Part | Where (under `backend/`) |
|---|---|
| SPLADE retriever | `app/services/sparse_search.py` |
| All 12 system configurations, both profiles | `benchmark/adapters.py` |
| Retrieval runs and scoring | `benchmark/runner.py` |
| Metrics, reporting tiers, paired comparison (functions) | `benchmark/metrics.py`, `evaluation.py`, `comparison.py` |
| Draft checks, pooling, annotation, adjudication, labels | `benchmark/prepare.py` and the modules it calls |

### Not built

- A corpus builder: nothing writes `manifest.json`, `passages.metadata.jsonl` or `passages.text.jsonl`.
- A step that turns reviewed drafts into a frozen `questions.json`.
- A loader that puts exactly the frozen passages into PostgreSQL.
- A command for system comparisons. `compare()` has no entry point and nothing loads stored results into it.
- The check that in-memory and pgvector rankings match (see Fair comparison).

The database backend has not been run against PostgreSQL. Its tests use SQLite and replace the pgvector search.

### Rules the code enforces

- **Test plan** (`backend/evaluation/benchmark/test_plan.v1.json`, committed; none exists yet). It must declare the ten required systems (`bm25`, `bge`, `bm25_bge`, `splade`, `bge_splade` and each with `+ce`), both profiles, and a revision for the BGE, SPLADE and CrossEncoder models. The SPLADE revision must be the one the retriever loads. An incomplete plan is refused when loaded, and a wrong model pin stops the first test run.
- **Partial pools** are exploratory. Annotating one needs `--exploratory`, and no label file can be built from those annotations.
- **Status.** Development scores are always `exploratory`. A test score is `official` only at the primary tier, fully judged and with no run problem.
- **Completion.** `prepare status` reports the benchmark complete only when every planned system has a fully judged score under both profiles on one label version. A finished evaluation below the primary tier counts as complete, and the tier is reported beside it.

### Known limits

- A test run flagged for unstable rankings or slow queries cannot be replaced: its rerun is flagged as repeated, so `status` never counts that system as finished.
- Scoring compares question versions, not wording, when the question file has another name.
- The run-once check on test looks only under the `--private-dir` given.

### Running it

From `backend/`, with `python -m benchmark.prepare --help` and `python -m benchmark.runner --help` for all options:

1. `prepare init` creates the private directories.
2. Put the frozen corpus and question files in place (no tool yet), then `prepare record --version v1 <files>` to record their hashes.
3. `runner retrieve --split dev --questions <file> --system <id> --profile standard`
4. `prepare pool`, `sheet`, `submit`, `agreement`, `adjudicate`, `labels`.
5. `prepare record` the label and annotation files, then `runner score`.

The runner uses cached model weights only. On a machine without them, add `--allow-download` to a development run first. The database backend reads `DATABASE_URL` from the environment, not from `.env`, and needs a database holding only the frozen passages.

Field names in `results.json` differ in places from Results format above: `prepare_seconds` replaces the top-level load and encode times, `memory_mb.accelerator_at_end` replaces `peak_accelerator`, the device is under `retrieval_config`, and SPLADE index figures carry a `splade_` prefix.

## Licensing in reports

Every result records the license of each model. Results from non-commercial models (`naver/splade-v3-distilbert`) are marked as research references. The existing CrossEncoder needs training-data review before commercial deployment; see [SPLADE_RESEARCH.md](SPLADE_RESEARCH.md).

## Open questions

Operational items only; none changes the methodology.

- How drafting is divided between the two developers.
- Who could act as the third independent reviewer.
- Which private channel is used to exchange private files.
- Whether enough suitable CC BY or CC0 papers exist in the chosen topics.
