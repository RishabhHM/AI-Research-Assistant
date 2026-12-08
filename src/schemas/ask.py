from pydantic import BaseModel, Field
from src.schemas.search import SearchMode


class AskRequest(BaseModel):
    """
    Request schema for asking questions about papers.
    """

    question: str = Field(min_length=3, max_length=1000, description="Question about arXiv papers")
    categories: list[str] = Field(default_factory=list, description="Only use papers in these arXiv categories")


class PaperSource(BaseModel):
    """
    A paper the answer cites.
    """

    arxiv_id: str
    title: str
    authors: list[str]
    pdf_url: str
    abstract_preview: str
    citation: int = Field(description="The number the answer cites it by, as in [2]")
    section: str = Field(description="The part of the paper the cited passage came from")


class AskTimings(BaseModel):
    retrieval_s: float
    generation_s: float
    total_s: float


class AskResponse(BaseModel):
    """
    Response schema for question answering endpoints.
    """

    answer: str
    sources: list[PaperSource]  # only the papers the answer cites
    refused: bool = Field(description="The papers don't cover the question (no sources)")
    uncited: bool = Field(description="An answer without a valid citation: it can't be checked against the papers")
    search_mode: SearchMode = Field(description="hybrid, or bm25 when the embedding model was unavailable")
    model: str
    passages_used: int
    timings: AskTimings
