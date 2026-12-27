from pathlib import Path

from app.config import settings
from app.services.corpus_pipeline import (
    DEFAULT_TOPIC_QUERIES,
    run_corpus_discovery,
)
from app.services.openalex import OpenAlexClient


PER_PAGE = 25
BACKEND_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = BACKEND_ROOT / "data" / "discovery"


def main() -> None:
    """Run the four-topic OpenAlex discovery using the free API allowance."""

    if not settings.openalex_api_key:
        raise SystemExit(
            "OPENALEX_API_KEY is missing. Add it to the repository-root .env."
        )

    print("ResearchGraph — OpenAlex corpus discovery")
    print("------------------------------------------")
    print(f"Topics: {len(DEFAULT_TOPIC_QUERIES)}")
    print(f"Maximum results requested: {len(DEFAULT_TOPIC_QUERIES) * PER_PAGE}")
    print(f"Per topic: {PER_PAGE}")
    print("Cache: enabled (7 days)")
    print("PDF downloads: disabled")
    print()

    for topic, query in DEFAULT_TOPIC_QUERIES.items():
        print(f"- {topic}: {query}")

    candidates = run_corpus_discovery(
        client=OpenAlexClient(),
        output_path=OUTPUT_DIR / "corpus_catalog.json",
        manifest_output_path=OUTPUT_DIR / "corpus_manifest.json",
        topic_queries=DEFAULT_TOPIC_QUERIES,
        per_page=PER_PAGE,
    )

    print()
    print("Discovery complete")
    print("------------------")
    print(f"Unique open-access PDF candidates: {len(candidates)}")

    for topic in DEFAULT_TOPIC_QUERIES:
        count = sum(topic in candidate.matched_topics for candidate in candidates)
        print(f"{topic}: {count} candidate matches")

    print()
    print(f"Catalog: {OUTPUT_DIR / 'corpus_catalog.json'}")
    print(f"Rights manifest: {OUTPUT_DIR / 'corpus_manifest.json'}")
    print("All rights remain pending review.")
    print("No PDFs were downloaded.")
    print("Search results are cached locally for seven days.")


if __name__ == "__main__":
    main()
