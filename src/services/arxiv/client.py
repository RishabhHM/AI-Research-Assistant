import logging
import random
import time
from collections.abc import Callable
from datetime import date
from urllib.parse import urlsplit, urlunsplit

import httpx
from src.config import ArxivSettings
from src.schemas.arxiv import ArxivPaper
from src.services.arxiv.exceptions import ArxivAPIError, ArxivParseError, PdfTooLargeError
from src.services.arxiv.parser import parse_feed
from src.services.arxiv.rate_limiter import RateLimiter

logger = logging.getLogger(__name__)

USER_AGENT = "AI-Research-Assistant/0.1 (+https://github.com/RishabhHM/AI-Research-Assistant)"
RETRYABLE_STATUS = {429, 500, 502, 503, 504}
MAX_BACKOFF_SECONDS = 60.0


class ArxivClient:
    """Sync arXiv API client. Every request goes through one rate limiter."""

    def __init__(
        self,
        settings: ArxivSettings,
        transport: httpx.BaseTransport | None = None,  # tests pass httpx.MockTransport
        sleep: Callable[[float], None] = time.sleep,
    ):
        self._settings = settings
        self._sleep = sleep
        self._limiter = RateLimiter(settings.rate_limit_delay, sleep=sleep)
        self._http = httpx.Client(
            timeout=settings.timeout_seconds,
            headers={"User-Agent": USER_AGENT},
            follow_redirects=True,
            transport=transport,
        )

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> "ArxivClient":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    def search(self, query: str, start: int = 0) -> tuple[list[ArxivPaper], int]:
        params = {
            "search_query": query,
            "start": start,
            "max_results": self._settings.max_results,
            "sortBy": "submittedDate",
            "sortOrder": "ascending",
        }
        return parse_feed(self._get(self._settings.base_url, params).text)

    def fetch_by_submitted_date(self, from_date: date, to_date: date) -> list[ArxivPaper]:
        """All papers in the configured category submitted between the two dates (inclusive, UTC)."""
        query = f"cat:{self._settings.search_category} AND submittedDate:[{from_date:%Y%m%d}0000 TO {to_date:%Y%m%d}2359]"
        papers: list[ArxivPaper] = []
        start = 0
        while True:
            page, total = self.search(query, start=start)
            papers.extend(page)
            start += self._settings.max_results
            if start >= total:
                break
            if not page:
                logger.warning("arXiv returned an empty page at start=%d of %d; stopping early", start, total)
                break
        logger.info("Fetched %d papers submitted %s to %s", len(papers), from_date, to_date)
        return papers

    def download_pdf(self, pdf_url: str, max_bytes: int) -> bytes:
        """Download a PDF through the shared rate limiter and retries. Raises if it isn't a PDF or is too big."""
        url = _export_host(pdf_url)
        response = self._get(url)

        declared = int(response.headers.get("Content-Length", 0))
        if declared > max_bytes or len(response.content) > max_bytes:
            raise PdfTooLargeError(f"PDF larger than {max_bytes // 1_000_000} MB: {url}")
        if not response.content.startswith(b"%PDF-"):
            raise ArxivAPIError(f"Not a PDF (Content-Type {response.headers.get('Content-Type')!r}): {url}")
        return response.content

    def _get(self, url: str, params: dict | None = None) -> httpx.Response:
        attempts = self._settings.max_retries + 1
        for attempt in range(1, attempts + 1):
            self._limiter.wait()
            retry_after = None
            try:
                response = self._http.get(url, params=params)
            except httpx.TransportError as e:  # timeouts, connection resets, DNS errors
                error = f"{type(e).__name__}: {e}"
            else:
                if response.status_code < 400:
                    return response
                if response.status_code not in RETRYABLE_STATUS:
                    raise ArxivAPIError(f"arXiv rejected the request (HTTP {response.status_code}): {_api_message(response)}")
                error = f"HTTP {response.status_code}"
                retry_after = _retry_after_seconds(response)

            if attempt == attempts:
                break
            delay = min(MAX_BACKOFF_SECONDS, max(retry_after or 0, self._backoff(attempt)))
            logger.warning("arXiv request failed (%s), attempt %d/%d; retrying in %.1fs", error, attempt, attempts, delay)
            self._sleep(delay)

        raise ArxivAPIError(f"arXiv request failed after {attempts} attempts: {error}")

    def _backoff(self, attempt: int) -> float:
        return self._settings.rate_limit_delay * 2 ** (attempt - 1) + random.uniform(0, 1)


def _api_message(response: httpx.Response) -> str:
    """arXiv explains API 400s inside an Atom error entry; other errors (e.g. 404 pages) are plain HTML."""
    if "xml" in response.headers.get("Content-Type", ""):
        try:
            parse_feed(response.text)
        except ArxivParseError as e:
            return str(e)
    return response.reason_phrase or response.text[:200]


def _retry_after_seconds(response: httpx.Response) -> float | None:
    value = response.headers.get("Retry-After", "")
    return float(value) if value.isdigit() else None


def _export_host(url: str) -> str:
    """arXiv asks automated clients to use export.arxiv.org (it serves the same PDFs)."""
    parts = urlsplit(url)
    if parts.netloc in {"arxiv.org", "www.arxiv.org"}:
        return urlunsplit(("https", "export.arxiv.org", parts.path, parts.query, ""))
    return url
