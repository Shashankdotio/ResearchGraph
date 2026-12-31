# SPLADE research

Status: desk research, checked 2026-12-30, followed by a prototype of the first candidate (see [Prototype check](#prototype-check-2026-12-30)). ResearchGraph still has no retrieval-quality results for SPLADE: nothing has been run on our corpus.

Project constraint: ResearchGraph may be commercialized in the future, and uses only free and open-source tools with no paid APIs or services.

Labels used below:

- **Verified**: read from a primary source, or from this repository and its installed packages.
- **Estimate**: calculated or judged from verified facts. Not measured.
- **Unknown**: not established.

## What SPLADE is

SPLADE turns a text into a sparse vector over a model vocabulary. Each non-zero dimension is a token with a weight, and may be a token that does not appear in the text (expansion). Relevance is the dot product of the query and passage vectors.

## Shortlist

| Role | Model | License | Why |
|---|---|---|---|
| First candidate | `ibm-granite/granite-embedding-30m-sparse` | Apache 2.0 | Smallest of the three; its card states that MS MARCO is not in the training corpus |
| Second comparator | `opensearch-project/opensearch-neural-sparse-encoding-doc-v3-distill` | Apache 2.0 | No neural model at query time; MS MARCO provenance needs review |
| Optional research reference | `naver/splade-v3-distilbert` | CC BY-NC-SA 4.0 | **Non-commercial only**; for comparison, not for any product path |

## Candidate models

All rows are verified from Hugging Face repository metadata and model cards unless marked. "Weights" is the size of the weight file needed for PyTorch inference, not the whole repository.

| Model | Architecture | Parameters | Weights | Dimensions | License | Access |
|---|---|---|---|---|---|---|
| [splade-cocondenser-ensembledistil](https://huggingface.co/naver/splade-cocondenser-ensembledistil) | BERT MLM, 12 layers | ~110M (estimate) | 438 MB | 30,522 | CC BY-NC-SA 4.0 | Open |
| [splade-v3](https://huggingface.co/naver/splade-v3) | BERT family (from [the report](https://arxiv.org/abs/2403.06789); config is gated) | ~110M (estimate) | 438 MB | 30,522 | CC BY-NC-SA 4.0 | Gated, automatic approval |
| [splade-v3-distilbert](https://huggingface.co/naver/splade-v3-distilbert) | DistilBERT MLM, 6 layers | ~67M (estimate) | 268 MB | 30,522 | CC BY-NC-SA 4.0 | Open |
| [opensearch doc-v3-distill](https://huggingface.co/opensearch-project/opensearch-neural-sparse-encoding-doc-v3-distill) | DistilBERT MLM for passages; queries use a weight lookup table, no neural model | 67M | 268 MB | 30,522 | Apache 2.0 | Open |
| [granite-embedding-30m-sparse](https://huggingface.co/ibm-granite/granite-embedding-30m-sparse) | RoBERTa MLM, 6 layers, hidden size 384 | 30M | 61 MB | 50,265 | Apache 2.0 | Open |
| [Splade_PP_en_v1](https://huggingface.co/prithivida/Splade_PP_en_v1) | BERT MLM, 12 layers (independent SPLADE++ implementation) | ~110M (estimate) | 438 MB | 30,522 | Apache 2.0 | Open |

Parameter estimates are weight-file bytes divided by 4 (32-bit floats).

Also seen and not shortlisted:

- [splade-v3-lexical](https://huggingface.co/naver/splade-v3-lexical) and [splade-v3-doc](https://huggingface.co/naver/splade-v3-doc): gated, CC BY-NC-SA 4.0. Useful later for efficiency ablations.
- [efficient-splade-VI-BT-large](https://huggingface.co/naver/efficient-splade-VI-BT-large-doc): separate document (DistilBERT) and query (2-layer BERT, ~18 MB) encoders, CC BY-NC-SA 4.0.
- [splade-tiny](https://huggingface.co/rasyosef/splade-tiny): 4.4M parameters, MIT. A community model, possibly useful for pipeline smoke tests only.

### Revisions to pin

| Model | Commit |
|---|---|
| naver/splade-cocondenser-ensembledistil | `49cf4c7b0db5b870a401ddf5e2669993ef3699c7` |
| naver/splade-v3 | `fdfeceb91d7b9de7985b38addd3ba9f53a59a355` |
| naver/splade-v3-distilbert | `2db06b86d65e316e2ca9907aa1aa8be6f8c4e739` |
| opensearch doc-v3-distill | `babf71f3c48695e2e53a978208e8aba48335e3c0` |
| ibm-granite/granite-embedding-30m-sparse | `ad82b1fd09541c998c8d45045d601c51fdb8a9b7` |
| prithivida/Splade_PP_en_v1 | `762be6a7206e2f299182705972a65e5c46e62be2` |

### Published effectiveness

These numbers are the authors' own, on public benchmarks. They say nothing yet about academic PDF passages. Numbers from different sources are not directly comparable.

| Model | MS MARCO MRR@10 | BEIR-13 nDCG@10 | Source |
|---|---|---|---|
| splade-v3 | 40.2 | 51.7 | [SPLADE-v3 report](https://arxiv.org/abs/2403.06789), Table 1 |
| splade-v3-distilbert | 38.7 | 50.0 | Same |
| splade-cocondenser-ensembledistil | 38.3 | not stated on card | Model card |
| granite-embedding-30m-sparse | not reported | 50.8 | IBM model card |

The report also compares against SPLADE++SelfDistil, a sibling of the cocondenser checkpoint above, not that checkpoint itself.

The OpenSearch card reports 0.517 nDCG@10 on its own BEIR subset, which differs from BEIR-13. Its training list includes datasets that also appear in BEIR (FEVER, FiQA, HotpotQA, NFCorpus, SciFact), so those scores should not be read as purely out-of-domain.

## Sparse output

- Dimensionality equals the model vocabulary: 30,522 (BERT family) or 50,265 (Granite).
- Passage and query vectors are mostly zeros. The number of non-zero entries depends on the model, the text and any cap.
- `SparseEncoder` accepts `max_active_dims` to cap non-zeros. The Granite card uses 192 for passages and 50 for queries.
- **Unknown:** the non-zero counts on our passages. Measure them before choosing a storage design.
- Maximum input is 512 tokens. The NAVER cards use 256 to reproduce their evaluation. Our chunks are up to 1,200 characters, roughly 250–350 tokens (estimate), so set 512 and record truncation counts.

## Memory and hardware

### Inference memory (estimate)

Weights are the smaller cost. The masked-language-model output has shape `batch × tokens × vocabulary` before pooling. At 32-bit precision with a 30,522 vocabulary:

| Batch | Tokens | Output tensor |
|---|---|---|
| 32 | 512 | ~2.0 GB |
| 8 | 512 | ~0.5 GB |
| 8 | 256 | ~0.25 GB |

This excludes weights, activations and the Python process. On 8 GB, start with batch size 4–8 and do not use the library default without checking it.

### Three different memory figures

| Figure | What it covers | Status |
|---|---|---|
| Model weights | Parameters only: about 61 MB (Granite) or 268 MB (the DistilBERT models) | File sizes verified |
| Activation and output memory | Intermediate tensors and the `batch × tokens × vocabulary` output; grows with batch size and length | Estimate |
| Total process memory | Python, PyTorch, tokenizer, weights, activations, stored vectors and any other loaded model | **Unknown** until measured |

Granite's 50,265 vocabulary makes its output tensor about 1.6 times larger than the figures above at the same batch and length (estimate).

### Hardware

- Apple's [13-inch M5 MacBook Air (2026) specification](https://support.apple.com/en-us/126320) lists 16 GB unified memory as standard, configurable to 24 GB or 32 GB. This verifies the product specification, not the configuration of any individual machine.
- When benchmarking, record each machine's actual details from `sysctl -n hw.memsize` and `system_profiler SPHardwareDataType`. Copy only the chip, model identifier and memory: the profiler output also contains serial numbers and hardware identifiers.
- No developer machine is recorded as verified in this document.

### Where it can run

| Machine | Assessment (estimates, unmeasured) |
|---|---|
| CPU | Feasible for a corpus of a few thousand passages |
| M2 MacBook Air, 8 GB | All three shortlisted models are plausible with small batches. Run one model per process. |
| M5 MacBook Air | All three are expected to fit |
| Google Colab (free tier) | Suitable for batch encoding; free to use but a hosted, non-open-source service, so keep it optional. GPU type is not guaranteed, limits vary, and sessions last at most 12 hours ([FAQ](https://research.google.com/colaboratory/faq.html)). |

### Apple Silicon (MPS)

- **Verified:** `SparseEncoder` accepts `device="mps"`, and by default converts outputs to sparse tensors.
- **Unknown:** whether every operation needed works on MPS with our PyTorch 2.16.0. PyTorch sparse support on MPS has historically been incomplete.
- Required before relying on acceleration: encode the same few passages and queries on CPU and on MPS, compare non-zero positions, weights and rankings within a stated tolerance, and fall back to CPU (or try `convert_to_sparse_tensor=False`) if they differ or fail.
- This test has not been run. It needs a model download, which is outside the current task.

## Library support

- **Verified:** the installed sentence-transformers 6.3.0 includes `sparse_encoder.SparseEncoder`, with `encode_query` and `encode_document`. No new package is expected for encoding.
- **Verified:** the shortlisted cards are tagged for sentence-transformers. Most show `SparseEncoder` usage; see also the [library's model list](https://sbert.net/docs/sparse_encoder/pretrained_models.html).
- Use `encode_query` for queries and `encode_document` for passages. Asymmetric models route them differently.
- **Verified:** the Granite model loads and encodes in this environment, on CPU and MPS.
- **Unknown:** that the other two models load cleanly here.

The three shortlisted models are not gated. `splade-v3` and its lexical and document variants need a Hugging Face account that has accepted the conditions, and an access token on each machine including Colab. Keep the token out of notebooks and Git.

## Licensing and training-data provenance

This is a summary for planning, not legal advice. Nothing here is a settled conclusion about what may be used commercially.

**A model license and training-data rights are separate questions.** An Apache 2.0 license on the weights does not by itself establish that every dataset used in training permits commercial use.

| Model | Model license | What is documented about training data | Review before commercial deployment |
|---|---|---|---|
| Granite sparse | Apache 2.0 | See below | Yes: dataset rights not independently verified |
| OpenSearch doc-v3-distill | Apache 2.0 | Card lists MS MARCO first, then other datasets including SQuAD, WikiAnswers, Yahoo Answers, S2ORC, FEVER and SciFact | **Yes: MS MARCO provenance** |
| `ms-marco-MiniLM-L-6-v2` (existing CrossEncoder) | Not checked in this research | Named for MS MARCO | **Yes: MS MARCO provenance, and verify its license** |
| splade-v3-distilbert | CC BY-NC-SA 4.0 | Trained with MS MARCO ([report](https://arxiv.org/abs/2403.06789)) | Not for commercial use under this license |

NAVER's [license](https://github.com/naver/splade/blob/main/LICENSE) requires attribution, forbids commercial use and requires adaptations to be shared under the same terms. Assume a fine-tuned NAVER checkpoint inherits this.

### Granite training data, as documented by IBM

The [model card](https://huggingface.co/ibm-granite/granite-embedding-30m-sparse) describes four sources:

1. unsupervised title-body pairs scraped from the web
2. publicly available pairs that IBM describes as having permissive, enterprise-friendly licenses
3. IBM-internal paired data for specific technical domains
4. IBM-generated synthetic data

Its dataset table includes, among others, SPECTER citations, Stack Exchange, Natural Questions, SQuAD 2.0, PAQ, S2ORC, WikiAnswers, arXiv, Wikipedia and PubMed. The card states that MS MARCO was not used because of its non-commercial license.

Not verified by us: the license or redistribution rights of each dataset, the web-scraped and internal data, how the synthetic data was generated, and which teacher was used for the knowledge distillation the card mentions.

Because the card lists arXiv, S2ORC and PubMed, the model may have seen papers in our corpus. Note this when reporting results.

### MS MARCO

[MS MARCO's terms](https://microsoft.github.io/msmarco/Notice) limit the dataset to non-commercial research. Whether that affects use of weights trained on it is unresolved.

## Storage and retrieval options

### Our database

- `docker-compose.yml` uses `pgvector/pgvector:pg17`. The stated target is PostgreSQL 18. **Unknown:** which server and pgvector version each developer actually runs. Check with `SELECT version();` and `SELECT extversion FROM pg_extension WHERE extname = 'vector';`.
- `paper_chunks.embedding` is `Vector(384)`. It is a dense BGE column and cannot hold SPLADE vectors.
- PostgreSQL has no built-in sparse vector type ([data types](https://www.postgresql.org/docs/18/datatype.html)). Sparse support comes from extensions or ordinary tables.

### Options

| Option | Dimensions and limits | Search | Extra storage | Complexity |
|---|---|---|---|---|
| In-memory SciPy CSR matrix (SciPy 1.18.1 is installed) | Any vocabulary | Exact dot product | None in the database | Low |
| pgvector `sparsevec`, no index | Up to 16,000 non-zeros | Exact scan, latency grows with rows | `8 × non-zeros + 16` bytes per row | Medium: new column and migration |
| pgvector `sparsevec` with HNSW (`sparsevec_ip_ops`) | Indexed rows limited to 1,000 non-zeros | Approximate, can lose recall | Row storage plus graph index (size unmeasured) | Medium to high |
| PostgreSQL table `(term_id, passage_id, weight)` with a B-tree on `term_id` | Any vocabulary | Exact SQL aggregation; cost grows with posting-list length | One row and index entry per non-zero | Medium |
| Separate inverted-index engine (for example Qdrant, OpenSearch, Seismic) | Engine specific | Built for this | A second system to run and sync | High |

Sources for pgvector limits and operators: [pgvector README](https://github.com/pgvector/pgvector/blob/master/README.md). `sparsevec` indices start at 1, while model token IDs start at 0.

Notes on other extensions:

- [pg_sparse](https://www.paradedb.com/blog/introducing-sparse) was ParadeDB's sparse extension. ParadeDB has deprecated it in favour of pgvector's `sparsevec`.
- [ParadeDB](https://github.com/paradedb/paradedb) (AGPL-3.0), [VectorChord-bm25](https://github.com/tensorchord/VectorChord-bm25) (AGPL-3.0 or ELv2) and [pg_textsearch](https://github.com/timescale/pg_textsearch) add BM25-style indexing. Their suitability for arbitrary SPLADE weights was not established.
- A GIN index is PostgreSQL's [inverted index](https://www.postgresql.org/docs/18/gin.html) for finding rows containing a term. It does not by itself rank by weighted dot product.

### Size and latency (estimate)

Assume 2,000 passages and 300 non-zeros each. `sparsevec` rows would take about 4.8 MB, and a CSR matrix about the same. At this scale exact search is practical and approximate indexing is unnecessary. Query latency will probably be dominated by query encoding, not by the search. All of this needs measurement.

## Integration with BM25 and BGE

- `reciprocal_rank_fusion` in `hybrid_search.py` takes two ranked lists and only needs each result to carry `chunk_id` and the passage fields. It can fuse BGE and SPLADE in an experiment without edits.
- Its output fields are named `semantic_rank` and `keyword_rank`. Passing SPLADE as the second list records SPLADE ranks under `keyword_rank`. A product integration would need clearer names or a three-list fusion.
- SPLADE should start as a separate benchmark component: no changes to the API, models, migrations or existing services.
- Running BGE, SPLADE and the CrossEncoder in one process raises memory use. Measure the combined figure before any API integration.

## Recommendation

For benchmarking, not a production decision:

1. **First candidate: `ibm-granite/granite-embedding-30m-sparse`.** Apache 2.0, about 61 MB of weights, no MS MARCO in its documented training corpus, and a published BEIR-13 score of 50.8 (IBM's figure). Its 50,265 vocabulary and tokenizer differ from the BERT-family models.
2. **Second comparator: `opensearch-project/opensearch-neural-sparse-encoding-doc-v3-distill`.** Apache 2.0 and cheap at query time. Review MS MARCO provenance before any commercial use.
3. **Optional research reference: `naver/splade-v3-distilbert`.** CC BY-NC-SA 4.0. Use only to put the permissive models in context, label its results as non-commercial, and keep it out of product code.

The choice can change after benchmarking on our own passages.

## Prototype check (2026-12-30)

`app/services/sparse_search.py` implements retrieval with `ibm-granite/granite-embedding-30m-sparse`, pinned to revision `ad82b1fd09541c998c8d45045d601c51fdb8a9b7`, with 192 active dimensions for passages, 50 for queries and a 512-token limit. It is a benchmark component only: no API, database or migration change.

Measured with `python -m scripts.smoke_test_sparse_search --device cpu --device mps` on five short made-up sentences, on one Apple M5 machine, using cached weights (sentence-transformers 6.3.0, transformers 5.27.1, torch 2.16.0). This checks that the code works. **It says nothing about retrieval quality, and the sizes and timings do not predict corpus behaviour.**

| Observation | CPU | MPS |
|---|---|---|
| Vocabulary dimensions | 50,265 | 50,265 |
| Non-zeros per passage (mean, max) | 60, 74 | 60, 74 |
| Index size, 5 passages | 6,000 bytes | 6,000 bytes |
| Query time | 8 to 9 ms | 9 to 14 ms |

- CPU and MPS gave the same non-zero positions, with weights differing by at most 3.9 × 10⁻⁶, and the same rankings.
- Text beyond 512 tokens is ignored, and the retriever counts such passages.
- Peak process memory was 911 MB for the whole script, which loads the model on both devices.

## Open questions

1. Do the licenses of Granite's and OpenSearch's training datasets permit the intended commercial use? This needs qualified review.
2. Does MS MARCO's restriction affect the OpenSearch model or the existing CrossEncoder? If it does, what replaces the reranker?
3. Is using a non-commercial model as an internal reference acceptable for a project that may be commercialized?
4. Which PostgreSQL and pgvector versions are actually in use?
5. How many non-zeros do our passages produce with each model? Still open: only made-up sentences have been encoded.
6. Does MPS match CPU output for these models? For Granite it did on the prototype sentences; open for the others and for our passages.
7. What are encoding speed and total process memory on each machine? Not yet measured on our passages.
8. Is Shashank open to a `sparsevec` migration later, if results justify it?

## Sources

- Model cards and repository metadata linked in the tables above
- [SPLADE-v3: New baselines for SPLADE](https://arxiv.org/abs/2403.06789)
- [SPLADE++ paper](https://arxiv.org/abs/2205.04733)
- [naver/splade repository](https://github.com/naver/splade) and [license](https://github.com/naver/splade/blob/main/LICENSE)
- [Sentence Transformers sparse encoder models](https://sbert.net/docs/sparse_encoder/pretrained_models.html)
- [pgvector README](https://github.com/pgvector/pgvector/blob/master/README.md)
- [PostgreSQL 18 data types](https://www.postgresql.org/docs/18/datatype.html) and [GIN indexes](https://www.postgresql.org/docs/18/gin.html)
- [Apple: MacBook Air (13-inch, M5) tech specs](https://support.apple.com/en-us/126320)
- [MS MARCO terms](https://microsoft.github.io/msmarco/Notice)
- [Google Colab FAQ](https://research.google.com/colaboratory/faq.html)
