from datetime import date, datetime
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator, model_validator

MAX_RESULT_WINDOW = 10_000  # OpenSearch refuses from + size beyond this (index.max_result_window)
MAX_FUSION_WINDOW = 100  # vector and hybrid rank this many papers per list, then page through them

SearchMode = Literal["bm25", "vector", "hybrid"]
DEFAULT_MODE: SearchMode = "hybrid"  # Step 9: P@5 0.675 vs bm25 0.625, MRR 0.875 vs 0.887 (the bar set before scoring)


class SearchQuery(BaseModel):
    """A validated search request. The query builder can assume everything here is valid."""

    model_config = ConfigDict(frozen=True)

    q: str = Field(min_length=1, max_length=500)
    categories: list[str] = Field(default_factory=list)
    published_from: date | None = None
    published_to: date | None = None
    sort: Literal["relevance", "date"] = "relevance"
    # Declared after sort so default_mode can see it. None = not given (FastAPI fills in defaults before validation).
    mode: SearchMode = Field(default=None, validate_default=True)
    size: int = Field(default=10, ge=1, le=50)
    offset: int = Field(default=0, ge=0)

    @field_validator("mode", mode="before")
    @classmethod
    def default_mode(cls, v: Any, info: ValidationInfo) -> Any:
        """No mode given: hybrid, except sort=date, which only bm25 can do (so ?sort=date keeps working on its own)."""
        if v is None:
            return "bm25" if info.data.get("sort") == "date" else DEFAULT_MODE
        return v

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
        if self.mode != "bm25":
            if self.sort == "date":
                raise ValueError("sort=date needs mode=bm25: a vector search has no cut-off, so 'newest' would be arbitrary")
            if self.offset + self.size > MAX_FUSION_WINDOW:
                raise ValueError(f"offset + size must be at most {MAX_FUSION_WINDOW} for mode={self.mode}")
        return self


class MatchedChunk(BaseModel):
    """Why a paper matched in vector or hybrid mode: its best chunk."""

    section: str
    snippet: str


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
    matched_chunk: MatchedChunk | None = None  # vector and hybrid: the paper's best chunk


class ChunkHit(BaseModel):
    """A paper's best-matching chunk from the vector search."""

    arxiv_id: str
    chunk_index: int
    section: str
    text: str
    score: float


class SearchResults(BaseModel):
    total: int  # bm25: matching papers; vector and hybrid: ranked papers available to page through
    hits: list[SearchHit]
    mode: SearchMode = "bm25"
