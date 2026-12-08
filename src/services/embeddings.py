"""Turn text into vectors with an Ollama embedding model."""

import httpx
from src.config import EmbeddingSettings


class EmbeddingError(Exception):
    """Ollama is unreachable, rejected the input (e.g. too long), or returned vectors of the wrong size."""


class EmbeddingUnavailable(EmbeddingError):
    """Ollama couldn't be reached (down, or timed out): retrying text by text won't help."""


class EmbeddingClient:
    """Sync, for Airflow tasks and scripts. Adds the model's document/query prefixes so callers can't forget them."""

    def __init__(self, host: str, settings: EmbeddingSettings, transport: httpx.BaseTransport | None = None):
        self._settings = settings
        self._client = httpx.Client(base_url=host, timeout=settings.timeout_seconds, transport=transport)

    def __enter__(self) -> "EmbeddingClient":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        self._client.close()

    @property
    def batch_size(self) -> int:
        """Texts per request to Ollama."""
        return self._settings.batch_size

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        size = self._settings.batch_size
        vectors: list[list[float]] = []
        for start in range(0, len(texts), size):
            vectors += self._embed([self._settings.document_prefix + text for text in texts[start : start + size]])
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self._embed([self._settings.query_prefix + text], timeout=self._settings.query_timeout_seconds)[0]

    def _embed(self, inputs: list[str], timeout: float | None = None) -> list[list[float]]:
        try:
            # truncate=False: text longer than the model's context is an error, not silently cut off.
            response = self._client.post(
                "/api/embed",
                json={"model": self._settings.model, "input": inputs, "truncate": False, "keep_alive": self._settings.keep_alive},
                timeout=timeout or self._settings.timeout_seconds,
            )
            response.raise_for_status()
        except httpx.HTTPStatusError as e:
            raise EmbeddingError(f"Ollama rejected the request ({e.response.status_code}): {e.response.text}") from e
        except httpx.HTTPError as e:
            raise EmbeddingUnavailable(f"Ollama unreachable: {e}") from e

        vectors = response.json().get("embeddings", [])
        if len(vectors) != len(inputs) or any(len(v) != self._settings.dimension for v in vectors):
            raise EmbeddingError(
                f"Expected {len(inputs)} vectors of {self._settings.dimension} dimensions from {self._settings.model}, "
                f"got {len(vectors)} of {sorted({len(v) for v in vectors})}"
            )
        return vectors
