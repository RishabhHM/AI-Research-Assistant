from fastapi import APIRouter
from src.schemas.ask import AskRequest, AskResponse, PaperSource

router = APIRouter(tags=["Ask"])


@router.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    """
    Answer a question using the paper collection.
    Mock: returns fixed data until retrieval and the LLM are wired in.
    """
    return AskResponse(
        answer=f"(mock) You asked: {request.question!r}. Real answers arrive once search and the LLM are connected.",
        sources=[
            PaperSource(
                arxiv_id="1706.03762",
                title="Attention Is All You Need",
                authors=["Ashish Vaswani", "Noam Shazeer", "Niki Parmar", "Jakob Uszkoreit"],
                pdf_url="https://arxiv.org/pdf/1706.03762",
                abstract_preview="The dominant sequence transduction models are based on complex recurrent or convolutional neural networks...",
            )
        ],
    )
