from datetime import datetime

from pydantic import BaseModel, Field


class ArxivPaper(BaseModel):
    """A paper as arXiv describes it, before it becomes our Paper row."""

    arxiv_id: str = Field(min_length=1, description="Without version, e.g. '1810.04805' or 'cs/0112017'")
    title: str = Field(min_length=1)
    authors: list[str]
    abstract: str
    categories: list[str]
    published_date: datetime  # pydantic parses "2018-10-11T00:50:01Z" into a UTC-aware datetime
    pdf_url: str
