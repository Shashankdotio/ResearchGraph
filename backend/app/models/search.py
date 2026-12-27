
from pydantic import BaseModel, ConfigDict, Field, field_validator


class SemanticSearchRequest(BaseModel):
    query: str = Field(
        min_length=1,
        max_length=2000,
        description="Natural-language research question.",
    )
    limit: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Maximum number of passages to retrieve.",
    )

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("Search query cannot be empty.")

        return value


class SearchResultItem(BaseModel):
    chunk_id: int
    paper_id: int
    paper_title: str
    document_id: int
    page_number: int
    chunk_index: int
    text: str
    cosine_distance: float
    similarity_score: float


class SemanticSearchResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    query: str
    total: int
    results: list[SearchResultItem]


class HybridSearchRequest(BaseModel):
    query: str = Field(
        min_length=1,
        max_length=2000,
        description="Natural-language research question.",
    )
    limit: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Number of final passages to return.",
    )
    candidate_limit: int = Field(
        default=20,
        ge=1,
        le=100,
        description="Number of candidates retrieved before reranking.",
    )

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Search query cannot be empty.")
        return value


class HybridSearchResultItem(BaseModel):
    chunk_id: int
    paper_id: int
    paper_title: str
    document_id: int
    page_number: int
    chunk_index: int
    text: str
    rrf_score: float
    semantic_rank: int | None
    keyword_rank: int | None
    reranker_score: float


class HybridSearchResponse(BaseModel):
    query: str
    total: int
    results: list[HybridSearchResultItem]
