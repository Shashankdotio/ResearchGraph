"""Non-zero dimensions of SPLADE passage vectors. It reports and changes nothing."""

import math
import os
import statistics
from collections.abc import Sequence
from pathlib import Path


def nonzero_statistics(counts: Sequence[int], cap: int) -> dict:
    """p90 is nearest-rank. "At cap" means the passage used every allowed term."""
    if not counts:
        raise ValueError("no passages to report on")

    ordered = sorted(counts)

    return {
        "passages": len(ordered),
        "cap": cap,
        "mean": sum(ordered) / len(ordered),
        "median": float(statistics.median(ordered)),
        "p90": ordered[math.ceil(0.9 * len(ordered)) - 1],
        "max": ordered[-1],
        "percent_at_cap": 100 * sum(c >= cap for c in ordered) / len(ordered),
    }


def passage_counts(retriever) -> list[int]:
    """Non-zeros per passage of an indexed SparseRetriever, without densifying."""
    matrix = retriever._matrix
    return matrix.indices()[0].bincount(minlength=matrix.shape[0]).tolist()


def corpus_report(public_dir: Path, private_dir: Path, device: str | None) -> str:
    """Encode the frozen passages with cached weights and report."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

    from app.services import sparse_search
    from benchmark.loader import load_corpus

    corpus = load_corpus(public_dir, private_dir)
    retriever = sparse_search.SparseRetriever(sparse_search.SparseConfig(device=device))
    retriever.index([
        sparse_search.Passage(i, corpus.passages[i].text) for i in sorted(corpus.passages)
    ])
    report = nonzero_statistics(
        passage_counts(retriever), retriever.config.passage_max_active_dims
    )
    return "\n".join(f"{name}: {value}" for name, value in report.items())
