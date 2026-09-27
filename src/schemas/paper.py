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
    """What the API returns."""

    model_config = ConfigDict(from_attributes=True)  # allows building this from a Paper ORM object

    id: UUID
    created_at: datetime
    updated_at: datetime
