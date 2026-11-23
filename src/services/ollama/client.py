import logging
from typing import Any

import httpx
from src.config import Settings

logger = logging.getLogger(__name__)


class OllamaClient:
    """
    Talks to the Ollama HTTP API. One shared instance per app.
    """

    def __init__(self, settings: Settings):
        self.default_model = settings.ollama_default_model
        self.embedding_model = settings.embedding.model
        self._client = httpx.AsyncClient(base_url=settings.ollama_host, timeout=settings.ollama_timeout)

    async def close(self) -> None:
        await self._client.aclose()

    async def list_models(self, timeout: float | None = None) -> list[str]:
        kwargs: dict[str, Any] = {}
        if timeout is not None:
            kwargs["timeout"] = timeout

        response = await self._client.get("/api/tags", **kwargs)
        response.raise_for_status()
        return [model["name"] for model in response.json().get("models", [])]
