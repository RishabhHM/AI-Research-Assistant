from fastapi.testclient import TestClient
from src.main import app

client = TestClient(app)  # no `with`: skips lifespan, so no database or services are needed


def test_ping():
    response = client.get("/api/v1/ping")
    assert response.status_code == 200
    assert response.json()["status"] == "OK"
