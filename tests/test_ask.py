from fastapi.testclient import TestClient
from src.main import app

client = TestClient(app)


def test_ask_returns_contract_shape():
    response = client.post("/api/v1/ask", json={"question": "What is self-attention?"})
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"answer", "sources"}
    assert {"arxiv_id", "title", "authors", "pdf_url", "abstract_preview"} <= set(body["sources"][0])


def test_ask_rejects_empty_question():
    assert client.post("/api/v1/ask", json={"question": ""}).status_code == 422


def test_ask_rejects_missing_question():
    assert client.post("/api/v1/ask", json={}).status_code == 422
