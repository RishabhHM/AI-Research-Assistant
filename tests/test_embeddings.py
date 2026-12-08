import json

import httpx
import pytest
from src.config import EmbeddingSettings
from src.services.embeddings import EmbeddingClient, EmbeddingError

SETTINGS = EmbeddingSettings(dimension=3, batch_size=2)


def fake_ollama(requests: list[dict], dimension: int = 3, status: int = 200) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.append(body)
        if status != 200:
            return httpx.Response(status, json={"error": "input length exceeds maximum context length"})
        return httpx.Response(200, json={"embeddings": [[0.1] * dimension for _ in body["input"]]})

    return httpx.MockTransport(handler)


def test_documents_are_batched_and_prefixed():
    requests: list[dict] = []
    with EmbeddingClient("http://ollama", SETTINGS, transport=fake_ollama(requests)) as client:
        vectors = client.embed_documents(["a", "b", "c"])

    assert len(vectors) == 3
    assert [r["input"] for r in requests] == [["search_document: a", "search_document: b"], ["search_document: c"]]
    assert all(r["model"] == "nomic-embed-text" and r["truncate"] is False for r in requests)
    assert all(r["keep_alive"] == "24h" for r in requests)  # otherwise Ollama unloads the model after 5 idle minutes


def test_query_uses_the_query_prefix():
    requests: list[dict] = []
    with EmbeddingClient("http://ollama", SETTINGS, transport=fake_ollama(requests)) as client:
        client.embed_query("graph neural networks")

    assert requests[0]["input"] == ["search_query: graph neural networks"]


def test_wrong_dimension_is_an_error():
    with EmbeddingClient("http://ollama", SETTINGS, transport=fake_ollama([], dimension=4)) as client:
        with pytest.raises(EmbeddingError, match="3 dimensions"):
            client.embed_query("x")


def test_rejected_input_is_an_error_with_ollamas_reason():
    with EmbeddingClient("http://ollama", SETTINGS, transport=fake_ollama([], status=400)) as client:
        with pytest.raises(EmbeddingError, match="maximum context length"):
            client.embed_documents(["a very long chunk"])


def test_queries_use_the_short_timeout_and_documents_the_long_one():
    timeouts: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        timeouts.append(request.extensions["timeout"]["read"])
        return httpx.Response(200, json={"embeddings": [[0.1] * 3 for _ in json.loads(request.content)["input"]]})

    with EmbeddingClient("http://ollama", SETTINGS, transport=httpx.MockTransport(handler)) as client:
        client.embed_query("agents")
        client.embed_documents(["a"])

    assert timeouts == [SETTINGS.query_timeout_seconds, SETTINGS.timeout_seconds]  # 30 s, then 120 s
