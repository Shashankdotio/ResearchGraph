import hashlib
import json
import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from app.config import PROJECT_ROOT, settings
from app.models.paper import PaperCreate


OPENALEX_API_URL = "https://api.openalex.org/works"
DEFAULT_CACHE_TTL_SECONDS = 7 * 24 * 60 * 60

SELECT_FIELDS = ",".join(
    [
        "id",
        "doi",
        "title",
        "publication_year",
        "authorships",
        "primary_location",
        "abstract_inverted_index",
        "open_access",
        "best_oa_location",
    ]
)


@dataclass
class OpenAccessMetadata:
    """Open-access and full-text location metadata for a paper."""

    is_oa: bool | None
    oa_status: str | None
    pdf_url: str | None
    landing_page_url: str | None
    license: str | None
    version: str | None
    repository: str | None


@dataclass
class OpenAlexWork:
    """A research paper and its associated access metadata."""

    paper: PaperCreate
    access: OpenAccessMetadata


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


def normalize_openalex_work(work: dict[str, Any]) -> OpenAlexWork:
    """Normalize paper metadata and open-access information."""

    paper = normalize_work(work)

    open_access = work.get("open_access") or {}
    location = work.get("best_oa_location") or {}
    source = location.get("source") or {}

    access = OpenAccessMetadata(
        is_oa=open_access.get("is_oa"),
        oa_status=open_access.get("oa_status"),
        pdf_url=location.get("pdf_url"),
        landing_page_url=location.get("landing_page_url"),
        license=location.get("license"),
        version=location.get("version"),
        repository=source.get("display_name"),
    )

    return OpenAlexWork(
        paper=paper,
        access=access,
    )


def classify_openalex_works(
    works: list[OpenAlexWork],
) -> dict[str, list[OpenAlexWork]]:
    """Group discovered papers by their open-access availability."""

    classified = {
        "oa_with_pdf": [],
        "oa_without_pdf": [],
        "not_oa": [],
        "unknown_access": [],
    }

    for work in works:
        access = work.access

        if access.is_oa is True:
            if access.pdf_url:
                classified["oa_with_pdf"].append(work)
            else:
                classified["oa_without_pdf"].append(work)

        elif access.is_oa is False:
            classified["not_oa"].append(work)

        else:
            classified["unknown_access"].append(work)

    return classified


class OpenAlexClient:
    """OpenAlex metadata client with an optional API key and disk cache.

    Search responses are cached locally for seven days by default. The API key
    is sent only as a request parameter; it is never written to the cache.
    """

    def __init__(
        self,
        api_key: str | None = None,
        cache_dir: Path | str | None = None,
        cache_ttl_seconds: int = DEFAULT_CACHE_TTL_SECONDS,
    ) -> None:
        if cache_ttl_seconds < 0:
            raise ValueError("cache_ttl_seconds cannot be negative.")

        self.api_key = (
            api_key if api_key is not None else settings.openalex_api_key
        )
        self.cache_dir = (
            Path(cache_dir)
            if cache_dir is not None
            else PROJECT_ROOT / "data" / "openalex_cache"
        )
        self.cache_ttl_seconds = cache_ttl_seconds

    def _cache_path(self, query: str, per_page: int) -> Path:
        """Build a deterministic cache filename without exposing the query."""

        cache_identity = json.dumps(
            {
                "query": query,
                "per_page": per_page,
                "select": SELECT_FIELDS,
            },
            sort_keys=True,
        )
        cache_hash = hashlib.sha256(
            cache_identity.encode("utf-8")
        ).hexdigest()
        return self.cache_dir / f"{cache_hash}.json"

    def _read_cache(self, cache_path: Path) -> list[dict[str, Any]] | None:
        """Return valid, unexpired cached records, if available."""

        if self.cache_ttl_seconds == 0:
            return None

        try:
            payload = json.loads(cache_path.read_text(encoding="utf-8"))
            fetched_at = float(payload["fetched_at"])
            results = payload["results"]

            if time.time() - fetched_at > self.cache_ttl_seconds:
                cache_path.unlink(missing_ok=True)
                return None

            if not isinstance(results, list):
                cache_path.unlink(missing_ok=True)
                return None

            return [
                item
                for item in results
                if isinstance(item, dict)
                and item.get("id")
                and item.get("title")
            ]
        except FileNotFoundError:
            return None
        except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
            # A broken cache must not prevent a fresh API request.
            try:
                cache_path.unlink(missing_ok=True)
            except OSError:
                pass
            return None

    def _write_cache(
        self,
        cache_path: Path,
        works: list[dict[str, Any]],
    ) -> None:
        """Persist API results atomically; cache failures are non-fatal."""

        if self.cache_ttl_seconds == 0:
            return

        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            payload = json.dumps(
                {"fetched_at": time.time(), "results": works},
                ensure_ascii=False,
            )

            temporary_path = None
            try:
                with tempfile.NamedTemporaryFile(
                    mode="w",
                    encoding="utf-8",
                    dir=cache_path.parent,
                    prefix=f"{cache_path.stem}.",
                    suffix=".tmp",
                    delete=False,
                ) as temporary_file:
                    temporary_file.write(payload)
                    temporary_path = Path(temporary_file.name)

                os.replace(temporary_path, cache_path)
            finally:
                if temporary_path is not None:
                    temporary_path.unlink(missing_ok=True)
        except OSError:
            # Search should still succeed if local caching is unavailable.
            return

    def _fetch_works(
        self,
        query: str,
        per_page: int,
    ) -> list[dict[str, Any]]:
        """Fetch raw work records, using the local cache when possible."""

        if not query.strip():
            raise ValueError("Search query cannot be empty.")

        if not 1 <= per_page <= 100:
            raise ValueError("per_page must be between 1 and 100.")

        cache_path = self._cache_path(query, per_page)
        cached_works = self._read_cache(cache_path)

        if cached_works is not None:
            return cached_works

        params: dict[str, Any] = {
            "search": query,
            "per-page": per_page,
            "select": SELECT_FIELDS,
        }

        if self.api_key:
            params["api_key"] = self.api_key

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
        works = [
            work
            for work in payload.get("results", [])
            if work.get("id") and work.get("title")
        ]

        self._write_cache(cache_path, works)

        return works

    def search_works(
        self,
        query: str,
        per_page: int = 10,
    ) -> list[PaperCreate]:
        """Search works and return paper metadata only."""

        works = self._fetch_works(query, per_page)

        return [
            normalize_work(work)
            for work in works
        ]

    def search_works_with_access(
        self,
        query: str,
        per_page: int = 10,
    ) -> list[OpenAlexWork]:
        """Search works and return paper plus access metadata."""

        works = self._fetch_works(query, per_page)

        return [
            normalize_openalex_work(work)
            for work in works
        ]

    def search_pdf_candidates(
        self,
        query: str,
        per_page: int = 10,
    ) -> list[OpenAlexWork]:
        """Return papers marked OA that have a PDF URL.

        A PDF URL does not independently establish redistribution rights.
        License information must be reviewed separately.
        """

        works = self.search_works_with_access(query, per_page)
        classified = classify_openalex_works(works)

        return classified["oa_with_pdf"]
