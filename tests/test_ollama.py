import json

import httpx
import pytest
from src.config import Settings
from src.services.ollama.client import Generation, LLMError, LLMTimeout, LLMUnavailable, OllamaClient

SETTINGS = Settings(_env_file=None)

FINAL = {"done": True, "prompt_eval_count": 812, "eval_count": 3, "total_duration": 2_500_000_000}


@pytest.fixture
def anyio_backend():
    return "asyncio"


def ollama(handler) -> OllamaClient:
    return OllamaClient(SETTINGS, transport=httpx.MockTransport(handler))


@pytest.mark.anyio
async def test_generate_sends_the_settings_and_parses_the_answer():
    requests: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        return httpx.Response(200, json={"response": " An answer [1]. ", **FINAL})

    result = await ollama(handler).generate("the prompt")

    assert result == Generation(text="An answer [1].", prompt_tokens=812, answer_tokens=3, seconds=2.5, prompt_cut=False)
    body = requests[0]
    assert (body["model"], body["prompt"], body["stream"], body["keep_alive"]) == ("llama3.2:3b", "the prompt", False, "30m")
    assert body["options"] == {"num_ctx": 8192, "num_predict": 300, "temperature": 0.1}  # num_ctx always sent
    assert "system" not in body  # only sent when given


@pytest.mark.anyio
async def test_instructions_are_sent_as_the_system_prompt():
    requests: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        return httpx.Response(200, json={"response": "ok", **FINAL})

    await ollama(handler).generate("passages and question", system="the rules")

    assert (requests[0]["system"], requests[0]["prompt"]) == ("the rules", "passages and question")


@pytest.mark.anyio
async def test_stream_yields_pieces_in_order_then_the_whole_generation():
    lines = [{"response": "An", "done": False}, {"response": " answer", "done": False}, {"response": "", **FINAL}]

    def handler(request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content)["stream"] is True
        return httpx.Response(200, content="\n".join(json.dumps(line) for line in lines).encode())

    events = [event async for event in ollama(handler).generate_stream("the prompt")]

    assert events[:2] == ["An", " answer"]
    assert isinstance(events[2], Generation) and events[2].text == "An answer" and events[2].answer_tokens == 3


@pytest.mark.anyio
async def test_a_prompt_read_as_about_num_ctx_tokens_is_flagged_as_cut():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"response": "cloudy", **FINAL, "prompt_eval_count": 8192})

    assert (await ollama(handler).generate("a very long prompt")).prompt_cut is True


def refuse(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError("Connection refused")


def stall(request: httpx.Request) -> httpx.Response:
    raise httpx.ReadTimeout("timed out")


def missing_model(request: httpx.Request) -> httpx.Response:
    return httpx.Response(404, json={"error": "model 'llama3.2:3b' not found"})


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("handler", "error", "message"),
    [(refuse, LLMUnavailable, "unreachable"), (stall, LLMTimeout, "within 60 s"), (missing_model, LLMError, "not found")],
)
@pytest.mark.parametrize("streaming", [False, True])
async def test_failures_become_errors_the_endpoint_can_map(handler, error, message, streaming):
    client = ollama(handler)

    with pytest.raises(error, match=message):
        if streaming:
            [event async for event in client.generate_stream("the prompt")]
        else:
            await client.generate("the prompt")
