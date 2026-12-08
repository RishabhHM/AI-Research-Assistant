from datetime import UTC, datetime

import pytest
from src.config import Settings
from src.dependencies import get_ask_service
from src.main import app
from src.schemas.search import SearchHit
from src.services.answering import AskService
from src.services.ollama.client import Generation
from src.services.prompt import Passage


def hit(arxiv_id: str) -> SearchHit:
    return SearchHit(
        arxiv_id=arxiv_id,
        title=f"Paper {arxiv_id}",
        authors=["Ada Lovelace"],
        abstract="An abstract.",
        categories=["cs.AI"],
        published_date=datetime(2026, 9, 1, tzinfo=UTC),
        pdf_url=f"https://arxiv.org/pdf/{arxiv_id}v1",
        score=1.0,
    )


@pytest.fixture
def asker(mocker):
    """The real AskService over a fake search and a fake LLM: tests the flow and the HTTP shape, not Ollama."""
    search = mocker.Mock()
    search.passages.return_value = (
        [Passage("A", "Paper A", "2 Method", "A text."), Passage("B", "Paper B", "Abstract", "B text.")],
        [hit("A"), hit("B")],
    )
    llm = mocker.Mock()
    llm.generate = mocker.AsyncMock(
        return_value=Generation(text="B does it [2].", prompt_tokens=500, answer_tokens=6, seconds=1.2, prompt_cut=False)
    )
    service = AskService(search, llm, Settings(_env_file=None))
    app.dependency_overrides[get_ask_service] = lambda: service
    yield search, llm
    app.dependency_overrides.clear()


def test_an_answer_returns_only_the_cited_papers_with_their_numbers(client, asker):
    body = client.post("/api/v1/ask", json={"question": "Who does it?"}).json()

    assert body["answer"] == "B does it [2]."
    assert [(s["arxiv_id"], s["citation"], s["section"]) for s in body["sources"]] == [("B", 2, "Abstract")]
    assert {"arxiv_id", "title", "authors", "pdf_url", "abstract_preview"} <= set(body["sources"][0])  # Stage 1 contract
    assert (body["refused"], body["uncited"], body["search_mode"], body["passages_used"]) == (False, False, "hybrid", 2)
    assert body["model"] == "llama3.2:3b" and body["timings"]["generation_s"] == 1.2


@pytest.mark.parametrize("body", [{"question": ""}, {}, {"question": "ok"}])
def test_invalid_questions_are_rejected_before_searching(client, asker, body):
    search, llm = asker

    assert client.post("/api/v1/ask", json=body).status_code == 422
    search.passages.assert_not_called()
    llm.generate.assert_not_called()
