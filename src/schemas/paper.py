from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class PaperBase(BaseModel):
    arxiv_id: str = Field(description="arXiv paper ID, e.g. '2401.00001'")
    title: str
    authors: list[str]
    abstract: str
    categories: list[str]
    published_date: datetime
    pdf_url: str


class PaperCreate(PaperBase):
    """What you supply when saving a paper; the server sets id and timestamps."""


class PaperResponse(PaperBase):
    """A paper in lists: metadata plus where its PDF is in the pipeline."""

    model_config = ConfigDict(from_attributes=True)  # allows building this from a Paper ORM object

    id: UUID
    pdf_status: str
    created_at: datetime
    updated_at: datetime


class SectionResponse(BaseModel):
    title: str
    text: str


class PaperDetailResponse(PaperResponse):
    """One paper, including its parsed content."""

    sections: list[SectionResponse] | None = None
    parser_version: str | None = None
    pdf_processed_at: datetime | None = None
    pdf_error: str | None = None


class PaperStats(BaseModel):
    total_papers: int
    by_status: dict[str, int]
    retries_exhausted: int
    latest_published_date: datetime | None
