
from typing import Any

import httpx

from app.models.paper import PaperCreate


OPENALEX_API_URL = "https://api.openalex.org/works"

SELECT_FIELDS = ",".join(
    [
        "id",
        "doi",
        "title",
        "publication_year",
        "authorships",
        "primary_location",
        "abstract_inverted_index",
    ]
)


def reconstruct_abstract(
    inverted_index: dict[str, list[int]] | None,
) -> str | None:
    """Reconstruct an abstract from OpenAlex's inverted index."""

    if not inverted_index:
        return None

    positioned_words = []

    for word, positions in inverted_index.items():
        for position in positions:
            positioned_words.append((position, word))

    positioned_words.sort(key=lambda item: item[0])

    return " ".join(word for _, word in positioned_words)


def normalize_work(work: dict[str, Any]) -> PaperCreate:
    """Convert an OpenAlex work into ResearchGraph's paper schema."""

    openalex_id = work["id"].rstrip("/").split("/")[-1]

    authors = [
        authorship["author"]["display_name"]
        for authorship in work.get("authorships", [])
        if authorship.get("author", {}).get("display_name")
    ]

    doi = work.get("doi")

    if doi:
        doi = doi.removeprefix("https://doi.org/")
        doi = doi.removeprefix("http://dx.doi.org/")

    primary_location = work.get("primary_location") or {}
    source = primary_location.get("source") or {}

    return PaperCreate(
        source_id=f"openalex:{openalex_id}",
        title=work["title"],
        abstract=reconstruct_abstract(
            work.get("abstract_inverted_index")
        ),
        authors=authors,
        publication_year=work.get("publication_year"),
        doi=doi,
        venue=source.get("display_name"),
        source_url=work["id"],
    )


class OpenAlexClient:
    """Client for retrieving research metadata from OpenAlex."""

    def search_works(
        self,
        query: str,
        per_page: int = 10,
    ) -> list[PaperCreate]:

        if not query.strip():
            raise ValueError("Search query cannot be empty.")

        if not 1 <= per_page <= 100:
            raise ValueError("per_page must be between 1 and 100.")

        params = {
            "search": query,
            "per-page": per_page,
            "select": SELECT_FIELDS,
        }

        response = httpx.get(
            OPENALEX_API_URL,
            params=params,
            timeout=20.0,
            headers={
                "User-Agent": "ResearchGraph/0.1 (academic research project)"
            },
        )

        response.raise_for_status()

        payload = response.json()

        return [
            normalize_work(work)
            for work in payload.get("results", [])
            if work.get("id") and work.get("title")
        ]
