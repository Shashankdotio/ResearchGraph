
from dataclasses import dataclass, field

from app.services.openalex import OpenAlexClient, OpenAlexWork


@dataclass
class CorpusCandidate:
    """A paper selected for the research corpus."""

    work: OpenAlexWork
    matched_topics: list[str] = field(default_factory=list)


def _deduplication_key(work: OpenAlexWork) -> str:
    """Generate a stable key using DOI or OpenAlex source ID."""

    doi = work.paper.doi

    if doi and doi.strip():
        normalized_doi = doi.strip().lower()
        normalized_doi = normalized_doi.removeprefix(
            "https://doi.org/"
        )
        normalized_doi = normalized_doi.removeprefix(
            "http://dx.doi.org/"
        )
        return f"doi:{normalized_doi}"

    return f"source:{work.paper.source_id}"


def discover_open_access_candidates(
    client: OpenAlexClient,
    topic_queries: dict[str, str],
    per_page: int = 10,
) -> list[CorpusCandidate]:
    """Discover and deduplicate open-access PDF candidates.

    Searches each topic independently and retains only works marked
    open access that also have a PDF URL.

    No PDF files are downloaded by this function.
    """

    if not topic_queries:
        raise ValueError("At least one topic query is required.")

    if not 1 <= per_page <= 100:
        raise ValueError("per_page must be between 1 and 100.")

    candidates_by_key: dict[str, CorpusCandidate] = {}

    for topic, query in topic_queries.items():
        if not topic.strip():
            raise ValueError("Topic names cannot be empty.")

        if not query.strip():
            raise ValueError(
                f"Search query for topic '{topic}' cannot be empty."
            )

        works = client.search_works_with_access(
            query=query,
            per_page=per_page,
        )

        for work in works:
            if work.access.is_oa is not True:
                continue

            if not work.access.pdf_url:
                continue

            key = _deduplication_key(work)

            if key in candidates_by_key:
                candidate = candidates_by_key[key]

                if topic not in candidate.matched_topics:
                    candidate.matched_topics.append(topic)

                continue

            candidates_by_key[key] = CorpusCandidate(
                work=work,
                matched_topics=[topic],
            )

    return list(candidates_by_key.values())
