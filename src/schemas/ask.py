from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    """
    Request schema for asking questions about papers.
    """

    question: str = Field(min_length=3, max_length=1000, description="Question about arXiv papers")


class PaperSource(BaseModel):
    """
    Schema for paper source (paper the answer was based on) information in responses.
    """

    arxiv_id: str
    title: str
    authors: list[str]
    pdf_url: str
    abstract_preview: str


class AskResponse(BaseModel):
    """
    Response schema for question answering endpoints.
    """

    answer: str
    sources: list[PaperSource]
