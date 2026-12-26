from pydantic import BaseModel, ConfigDict, Field


class PaperCreate(BaseModel):
    """Fields accepted when adding a paper to the catalog."""

    model_config = ConfigDict(extra="forbid")

    source_id: str = Field(min_length=1, max_length=200)
    title: str = Field(min_length=1, max_length=1000)
    abstract: str | None = None
    authors: list[str] = Field(default_factory=list)
    publication_year: int | None = Field(default=None, ge=1800, le=2200)
    doi: str | None = Field(default=None, max_length=200)
    venue: str | None = Field(default=None, max_length=500)
    source_url: str | None = Field(default=None, max_length=2000)


class PaperRead(BaseModel):
    """Paper metadata returned by the API."""

    id: int
    source_id: str
    title: str
    abstract: str | None
    authors: list[str]
    publication_year: int | None
    doi: str | None
    venue: str | None
    source_url: str | None
    created_at: str


class PaperList(BaseModel):
    """Paginated paper catalog response."""

    items: list[PaperRead]
    total: int
    limit: int
    offset: int
