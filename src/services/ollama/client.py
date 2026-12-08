import json
import logging
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

import httpx
from src.config import Settings

logger = logging.getLogger(__name__)


class LLMError(Exception):
    """Ollama refused or failed the request (e.g. the model isn't pulled)."""


class LLMUnavailable(LLMError):
    """Ollama couldn't be reached."""


class LLMTimeout(LLMError):
    """Ollama didn't answer within the timeout."""


@dataclass(frozen=True)
class Generation:
    text: str
    prompt_tokens: int
    answer_tokens: int
    seconds: float
    prompt_cut: bool  # Ollama read about num_ctx tokens: the start of the prompt was probably dropped


class OllamaClient:
    """
    Talks to the Ollama HTTP API. One shared instance per app.
    """

    def __init__(self, settings: Settings, transport: httpx.AsyncBaseTransport | None = None):
        self._generation = settings.generation
        self.generation_model = settings.generation.model
        self.embedding_model = settings.embedding.model
        self._client = httpx.AsyncClient(
            base_url=settings.ollama_host, timeout=settings.generation.timeout_seconds, transport=transport
        )

    async def close(self) -> None:
        await self._client.aclose()

    async def list_models(self, timeout: float | None = None) -> list[str]:
        kwargs: dict[str, Any] = {}
        if timeout is not None:
            kwargs["timeout"] = timeout

        response = await self._client.get("/api/tags", **kwargs)
        response.raise_for_status()
        return [model["name"] for model in response.json().get("models", [])]

    async def generate(self, prompt: str, system: str = "") -> Generation:
        """The whole answer at once. `system` holds the instructions (sent as the model's system prompt)."""
        try:
            response = await self._client.post("/api/generate", json=self._body(prompt, system, stream=False))
            response.raise_for_status()
        except httpx.HTTPError as e:
            raise self._error(e) from e
        data = response.json()
        return self._result(data["response"], data)

    async def generate_stream(self, prompt: str, system: str = "") -> AsyncIterator[str | Generation]:
        """Text pieces as they are written, then the final Generation. Closing the iterator stops Ollama."""
        pieces: list[str] = []
        try:
            async with self._client.stream("POST", "/api/generate", json=self._body(prompt, system, stream=True)) as response:
                if response.is_error:
                    await response.aread()  # while streaming, the error body hasn't been read yet
                    response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line:
                        continue
                    data = json.loads(line)
                    if data.get("response"):
                        pieces.append(data["response"])
                        yield data["response"]
                    if data.get("done"):
                        yield self._result("".join(pieces), data)
        except httpx.HTTPError as e:
            raise self._error(e) from e

    def _body(self, prompt: str, system: str, stream: bool) -> dict[str, Any]:
        g = self._generation
        body: dict[str, Any] = {
            "model": g.model,
            "prompt": prompt,
            "stream": stream,
            "keep_alive": g.keep_alive,
            # num_ctx always sent: without it Ollama uses 2,048 and silently drops the start of a longer prompt
            "options": {"num_ctx": g.num_ctx, "num_predict": g.num_predict, "temperature": g.temperature},
        }
        if system:
            body["system"] = system  # rules in the system prompt were followed better than inline (Stage 5 Step 3)
        return body

    def _result(self, text: str, data: dict[str, Any]) -> Generation:
        prompt_tokens = data.get("prompt_eval_count", 0)
        # A cut prompt is read as about num_ctx tokens (Step 1). The prompt builder's budget should make this impossible.
        cut = prompt_tokens >= self._generation.num_ctx - self._generation.num_predict
        if cut:
            logger.warning(
                "Ollama read %d prompt tokens (num_ctx %d): the prompt was probably cut", prompt_tokens, self._generation.num_ctx
            )
        return Generation(
            text=text.strip(),
            prompt_tokens=prompt_tokens,
            answer_tokens=data.get("eval_count", 0),
            seconds=data.get("total_duration", 0) / 1e9,
            prompt_cut=cut,
        )

    def _error(self, e: httpx.HTTPError) -> LLMError:
        if isinstance(e, httpx.TimeoutException):
            return LLMTimeout(f"Ollama didn't answer within {self._generation.timeout_seconds:.0f} s")
        if isinstance(e, httpx.HTTPStatusError):
            return LLMError(f"Ollama rejected the request ({e.response.status_code}): {e.response.text}")
        return LLMUnavailable(f"Ollama unreachable: {e}")
