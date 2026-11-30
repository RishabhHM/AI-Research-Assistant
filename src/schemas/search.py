from datetime import date, datetime
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

MAX_RESULT_WINDOW = 10_000  # OpenSearch refuses from + size beyond this (index.max_result_window)


class SearchQuery(BaseModel):
    """A validated search request. The query builder can assume everything here is valid."""

    model_config = ConfigDict(frozen=True)

    q: str = Field(min_length=1, max_length=500)
    categories: list[str] = Field(default_factory=list)
    published_from: date | None = None
    published_to: date | None = None
    sort: Literal["relevance", "date"] = "relevance"
    size: int = Field(default=10, ge=1, le=50)
    offset: int = Field(default=0, ge=0)

    @field_validator("q", mode="before")
    @classmethod
    def strip_query(cls, v: str) -> str:
        return v.strip() if isinstance(v, str) else v

    @model_validator(mode="after")
    def check_ranges(self) -> Self:
        if self.offset + self.size > MAX_RESULT_WINDOW:
            raise ValueError(f"offset + size must be at most {MAX_RESULT_WINDOW}")
        if self.published_from and self.published_to and self.published_from > self.published_to:
            raise ValueError("published_from must not be after published_to")
        return self


class SearchHit(BaseModel):
    arxiv_id: str
    title: str
    authors: list[str]
    abstract: str
    categories: list[str]
    published_date: datetime
    pdf_url: str
    score: float
    title_highlight: str | None = None  # the title with matches in <mark>, if the title matched
    abstract_highlights: list[str] = Field(default_factory=list)  # up to 2 fragments where the abstract matched


class ChunkHit(BaseModel):
    """A paper's best-matching chunk from the vector search."""

    arxiv_id: str
    chunk_index: int
    section: str
    text: str
    score: float


class SearchResults(BaseModel):
    total: int
    hits: list[SearchHit]
