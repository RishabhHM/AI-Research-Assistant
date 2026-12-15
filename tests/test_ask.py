import json
from datetime import UTC, datetime

import pytest
from opensearchpy.exceptions import ConnectionError as OpenSearchConnectionError
from opensearchpy.exceptions import NotFoundError
from src.config import Settings
from src.dependencies import get_ask_service
from src.main import app
from src.schemas.search import SearchHit
from src.services.answering import AskService
from src.services.embeddings import EmbeddingUnavailable
from src.services.ollama.client import Generation, LLMError, LLMTimeout, LLMUnavailable
from src.services.prompt import REFUSAL, Passage

QUESTION = {"question": "Who does it?"}
PASSAGES = [Passage("A", "Paper A", "2 Method", "A text."), Passage("B", "Paper B", "Abstract", "B text.")]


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


def generation(text: str = "B does it [2].", prompt_cut: bool = False) -> Generation:
    return Generation(text=text, prompt_tokens=500, answer_tokens=6, seconds=1.2, prompt_cut=prompt_cut)


def fake_stream(*pieces: str, final: Generation | None = None, fail: Exception | None = None):
    """Stands in for OllamaClient.generate_stream: the pieces, then the Generation, or an error partway."""

    async def stream(prompt: str, system: str = ""):
        for piece in pieces:
            yield piece
        if fail:
            raise fail
        yield final or generation("".join(pieces))

    return stream


def events(response) -> list[tuple[str, dict]]:
    """A server-sent-events body as (event, data) pairs."""
    pairs, event = [], ""
    for line in response.text.splitlines():
        if line.startswith("event: "):
            event = line.removeprefix("event: ")
        elif line.startswith("data: "):
            pairs.append((event, json.loads(line.removeprefix("data: "))))
    return pairs


def without_timings(body: dict) -> dict:
    return {key: value for key, value in body.items() if key != "timings"}


@pytest.fixture
def asker(mocker):
    """The real AskService over a fake search and a fake LLM: tests the flow and the HTTP shape, not Ollama."""
    search = mocker.Mock()
    search.passages.return_value = (PASSAGES, [hit("A"), hit("B")])
    llm = mocker.Mock()
    llm.generate = mocker.AsyncMock(return_value=generation())
    llm.generate_stream = mocker.Mock(side_effect=fake_stream("B does", " it [2]."))
    service = AskService(search, llm, Settings(_env_file=None))
    app.dependency_overrides[get_ask_service] = lambda: service
    yield search, llm
    app.dependency_overrides.clear()


# --- /ask ---


def test_an_answer_returns_only_the_cited_papers_with_their_numbers(client, asker):
    body = client.post("/api/v1/ask", json=QUESTION).json()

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


def test_nothing_retrieved_is_a_refusal_without_asking_the_model(client, asker):
    search, llm = asker
    search.passages.return_value = ([], [])

    body = client.post("/api/v1/ask", json=QUESTION).json()

    assert (body["answer"], body["refused"], body["sources"], body["passages_used"]) == (REFUSAL, True, [], 0)
    llm.generate.assert_not_called()  # nothing to answer from: no ~3 s model call


def test_a_refusal_has_no_sources_even_with_a_stray_citation(client, asker):
    search, llm = asker
    llm.generate.return_value = generation(f"{REFUSAL} [1]")

    body = client.post("/api/v1/ask", json=QUESTION).json()

    assert (body["answer"], body["refused"], body["uncited"], body["sources"]) == (REFUSAL, True, False, [])


def test_an_uncited_answer_is_kept_but_flagged(client, asker):
    search, llm = asker
    llm.generate.return_value = generation("Paper B does it.")  # named by title, no [n]

    body = client.post("/api/v1/ask", json=QUESTION).json()

    assert (body["answer"], body["uncited"], body["refused"], body["sources"]) == ("Paper B does it.", True, False, [])


def test_embedding_failure_falls_back_to_bm25_and_says_so(client, asker):
    search, llm = asker
    search.passages.side_effect = [EmbeddingUnavailable("Ollama unreachable"), (PASSAGES, [hit("A"), hit("B")])]

    body = client.post("/api/v1/ask", json=QUESTION).json()

    assert body["search_mode"] == "bm25" and body["sources"][0]["arxiv_id"] == "B"
    assert search.passages.call_args.args[0].mode == "bm25"  # the retry asked for keywords only


@pytest.mark.parametrize(
    ("error", "status", "detail"),
    [
        (LLMUnavailable("down"), 503, "language model is unavailable"),
        (LLMTimeout("Ollama didn't answer within 60 s"), 504, "within 60 s"),
        (LLMError("Ollama rejected the request (404): model not found"), 502, "model not found"),
    ],
)
def test_model_failures_have_their_own_status(client, asker, error, status, detail):
    search, llm = asker
    llm.generate.side_effect = error

    response = client.post("/api/v1/ask", json=QUESTION)

    assert response.status_code == status and detail in response.json()["detail"]


def test_a_cut_prompt_is_a_500_not_an_answer(client, asker):
    search, llm = asker
    llm.generate.return_value = generation(prompt_cut=True)

    response = client.post("/api/v1/ask", json=QUESTION)

    assert response.status_code == 500 and "prompt too long" in response.json()["detail"]


@pytest.mark.parametrize(
    ("error", "detail"),
    [
        (NotFoundError(404, "index_not_found_exception", {}), "not built yet"),
        (OpenSearchConnectionError("N/A", "Connection refused", Exception("refused")), "temporarily unavailable"),
    ],
)
def test_search_failures_are_503s(client, asker, error, detail):
    search, llm = asker
    search.passages.side_effect = error

    response = client.post("/api/v1/ask", json=QUESTION)

    assert response.status_code == 503 and detail in response.json()["detail"]


# --- /ask/stream ---


def test_stream_sends_passages_then_tokens_then_the_ask_response(client, asker):
    stream = events(client.post("/api/v1/ask/stream", json=QUESTION))
    answer = client.post("/api/v1/ask", json=QUESTION).json()

    assert [event for event, _ in stream] == ["passages", "token", "token", "done"]
    assert [data["text"] for event, data in stream if event == "token"] == ["B does", " it [2]."]
    assert without_timings(stream[-1][1]) == without_timings(answer)  # one shape for both endpoints


def test_passages_event_numbers_the_passages_the_model_sees(client, asker):
    passages = events(client.post("/api/v1/ask/stream", json=QUESTION))[0][1]

    assert passages["search_mode"] == "hybrid"
    assert [(p["number"], p["arxiv_id"], p["section"], p["pdf_url"]) for p in passages["passages"]] == [
        (1, "A", "2 Method", "https://arxiv.org/pdf/Av1"),
        (2, "B", "Abstract", "https://arxiv.org/pdf/Bv1"),
    ]


def test_stream_with_nothing_retrieved_refuses_without_asking_the_model(client, asker):
    search, llm = asker
    search.passages.return_value = ([], [])

    stream = events(client.post("/api/v1/ask/stream", json=QUESTION))

    assert [event for event, _ in stream] == ["passages", "done"]
    assert stream[0][1]["passages"] == [] and stream[1][1]["refused"] is True
    llm.generate_stream.assert_not_called()


@pytest.mark.parametrize(
    ("error", "status"),
    [(LLMUnavailable("down"), 503), (LLMTimeout("slow"), 504), (LLMError("Ollama rejected the request (404)"), 502)],
)
def test_a_failure_mid_stream_is_an_error_event_after_the_text_so_far(client, asker, error, status):
    search, llm = asker
    llm.generate_stream.side_effect = fake_stream("Partial", fail=error)

    response = client.post("/api/v1/ask/stream", json=QUESTION)

    assert response.status_code == 200  # the status line was already sent when the model failed
    assert [event for event, _ in events(response)] == ["passages", "token", "error"]  # no "done": the text isn't final
    assert events(response)[-1][1]["status"] == status


def test_a_cut_prompt_found_at_the_end_of_a_stream_is_an_error_event(client, asker):
    search, llm = asker
    llm.generate_stream.side_effect = fake_stream("An answer [1].", final=generation(prompt_cut=True))

    stream = events(client.post("/api/v1/ask/stream", json=QUESTION))

    assert [event for event, _ in stream] == ["passages", "token", "error"]
    assert stream[-1][1]["status"] == 500


def test_a_search_failure_before_the_stream_is_a_plain_503(client, asker):
    search, llm = asker
    search.passages.side_effect = OpenSearchConnectionError("N/A", "Connection refused", Exception("refused"))

    response = client.post("/api/v1/ask/stream", json=QUESTION)

    assert response.status_code == 503  # not a 200 with an error event: nothing was streamed yet
    assert "temporarily unavailable" in response.json()["detail"]
