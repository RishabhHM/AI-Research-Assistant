import pytest
from fastapi.testclient import TestClient
from src.main import app


@pytest.fixture
def client() -> TestClient:
    """HTTP client for the API, without lifespan, so no database or services are needed."""
    return TestClient(app)
