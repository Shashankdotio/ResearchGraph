"""Run the real Granite sparse model on a few sample passages.

The first run downloads about 63 MB into the Hugging Face cache.

    python -m scripts.smoke_test_sparse_search --device cpu
    python -m scripts.smoke_test_sparse_search --device mps

Passing --device twice also compares the passage vectors of the two devices.
"""

import argparse
import json
import resource
import sys
import time

from app.services.sparse_search import Passage, SparseConfig, SparseRetriever

# Short made-up sentences for this test. They are not corpus passages.
PASSAGES = [
    Passage(1, "A Transformer was compared with an LSTM for detecting falls "
               "from smartwatch accelerometer signals."),
    Passage(2, "Linear models forecast electricity load about as well as "
               "attention-based networks on long horizons."),
    Passage(3, "Reciprocal rank fusion merges BM25 and dense retrieval rankings "
               "before a cross-encoder reranks them."),
    Passage(4, "Large language models extracted material names and critical "
               "temperatures from superconductor papers."),
    Passage(5, "Learned sparse retrieval expands a query with related vocabulary "
               "terms and weights each one."),
]
QUERIES = [
    "Which architecture works better for wearable fall detection?",
    "How can vocabulary mismatch be handled in search?",
    "Extracting data from materials science articles",
]


def run(device: str) -> tuple[SparseRetriever, dict]:
    retriever = SparseRetriever(SparseConfig(device=device))
    retriever.index(PASSAGES)

    queries = []
    for query in QUERIES:
        started = time.perf_counter()
        results = retriever.search(query, top_k=3)
        queries.append({
            "query": query,
            "milliseconds": round((time.perf_counter() - started) * 1000, 1),
            "results": [(r.rank, r.passage_id, round(r.score, 3)) for r in results],
        })

    model = retriever._model
    query_vector = model.encode_query([QUERIES[0]], max_active_dims=50,
                                      save_to_cpu=True)
    report = {
        "queries": queries,
        "query_0_nonzeros": int(query_vector.coalesce().values().numel()),
        "query_0_top_tokens": [
            (token, round(weight, 2))
            for token, weight in model.decode(query_vector[0], top_k=10)
        ],
        "metadata": retriever.metadata(),
    }
    return retriever, report


def check_truncation(retriever: SparseRetriever) -> dict:
    """Text after the token limit should not change the passage vector."""
    long_text = "retrieval " * 600
    model = retriever._model
    vectors = model.encode_document(
        [long_text, long_text + "smartwatch superconductor forecasting"],
        max_active_dims=192,
        save_to_cpu=True,
    ).to_dense()
    probe = SparseRetriever(retriever.config, model_loader=lambda *_: model)
    probe.index([Passage(1, long_text)])

    return {
        "tokens_in_long_text": len(model.tokenizer(long_text, verbose=False)["input_ids"]),
        "max_seq_length": model.max_seq_length,
        "reported_truncated_passages": probe.metadata()["index"]["truncated_passages"],
        "suffix_beyond_limit_ignored": bool(
            (vectors[0] - vectors[1]).abs().max() < 1e-5
        ),
    }


def compare(first: SparseRetriever, second: SparseRetriever) -> dict:
    """Compare two small passage matrices. Densified only for this check."""
    a, b = first._matrix.to_dense(), second._matrix.to_dense()
    return {
        "same_nonzero_positions": bool(((a != 0) == (b != 0)).all()),
        "max_absolute_weight_difference": float((a - b).abs().max()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", action="append", choices=["cpu", "mps", "cuda"])
    devices = parser.parse_args().device or ["cpu"]

    retrievers = []
    for device in devices:
        retriever, report = run(device)
        retrievers.append(retriever)
        print(json.dumps({"requested_device": device, **report}, indent=1))

    print(json.dumps({"truncation": check_truncation(retrievers[0])}))

    if len(retrievers) == 2:
        print(json.dumps({"comparison": compare(*retrievers)}))

    # ru_maxrss is bytes on macOS and kilobytes on Linux.
    scale = 1 if sys.platform == "darwin" else 1024
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale
    print(json.dumps({"peak_rss_mb": round(peak / 1e6)}))


if __name__ == "__main__":
    main()
