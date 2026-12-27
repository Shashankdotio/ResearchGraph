
from pathlib import Path

from app.services.corpus_discovery import (
    CorpusCandidate,
    discover_open_access_candidates,
)
from app.services.corpus_export import (
    export_candidates_to_json,
    export_manifest_to_json,
)
from app.services.manifest_builder import build_corpus_manifest
from app.services.openalex import OpenAlexClient


DEFAULT_TOPIC_QUERIES = {
    "transformers_attention": (
        "transformers attention mechanisms in deep learning"
    ),
    "sequence_models": (
        "RNN LSTM GRU sequence modeling"
    ),
    "time_series": (
        "deep learning time series forecasting"
    ),
    "wearable_sensors": (
        "wearable sensor machine learning activity recognition"
    ),
}


def run_corpus_discovery(
    client: OpenAlexClient,
    output_path: str | Path,
    topic_queries: dict[str, str] | None = None,
    per_page: int = 10,
    manifest_output_path: str | Path | None = None,
) -> list[CorpusCandidate]:
    """
    Discover papers across research topics and export the catalog.

    Optionally generates a separate rights-review manifest.

    This function does not download PDFs or import papers into PostgreSQL.
    """

    queries = (
        topic_queries
        if topic_queries is not None
        else DEFAULT_TOPIC_QUERIES
    )

    candidates = discover_open_access_candidates(
        client=client,
        topic_queries=queries,
        per_page=per_page,
    )

    # Export the original discovery catalog.
    export_candidates_to_json(
        candidates=candidates,
        output_path=output_path,
    )

    # Optionally build and export the rights-review manifest.
    if manifest_output_path is not None:
        manifest = build_corpus_manifest(candidates)

        export_manifest_to_json(
            entries=manifest,
            output_path=manifest_output_path,
        )

    return candidates
