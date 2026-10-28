from datetime import date
from pathlib import Path

import httpx
import pytest
from src.config import ArxivSettings
from src.services.arxiv.client import USER_AGENT, ArxivClient
from src.services.arxiv.exceptions import ArxivAPIError, PdfTooLargeError

FEED = (Path(__file__).parent / "fixtures" / "arxiv_feed.xml").read_text()
ERROR_FEED = """<feed xmlns="http://www.w3.org/2005/Atom">
  <entry><id>http://arxiv.org/api/errors#incorrect_id_format</id>
  <summary>incorrect id format for 1234</summary></entry></feed>"""


def make_client(responses: list, **settings) -> tuple[ArxivClient, list[httpx.Request], list[float]]:
    """A client whose 'arXiv' answers with `responses` in order. Returns (client, requests seen, sleeps)."""
    requests: list[httpx.Request] = []
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        result = responses[len(requests) - 1]
        if isinstance(result, Exception):
            raise result
        return result

    client = ArxivClient(
        ArxivSettings(**{"max_retries": 2, **settings}), transport=httpx.MockTransport(handler), sleep=sleeps.append
    )
    return client, requests, sleeps


def test_search_sends_query_and_parses_feed():
    client, requests, _ = make_client([httpx.Response(200, text=FEED)])

    papers, total = client.search("cat:cs.AI", start=100)

    assert total == 3 and len(papers) == 2
    assert requests[0].url.params["search_query"] == "cat:cs.AI"
    assert requests[0].url.params["start"] == "100"
    assert requests[0].headers["User-Agent"] == USER_AGENT


def test_retries_server_error_then_succeeds():
    client, requests, _ = make_client([httpx.Response(503), httpx.Response(200, text=FEED)])

    client.search("cat:cs.AI")

    assert len(requests) == 2


def test_retries_network_error_then_succeeds():
    client, requests, _ = make_client([httpx.ConnectError("connection reset"), httpx.Response(200, text=FEED)])

    client.search("cat:cs.AI")

    assert len(requests) == 2


def test_gives_up_after_max_retries():
    client, requests, _ = make_client([httpx.Response(503)] * 3, max_retries=2)

    with pytest.raises(ArxivAPIError, match="after 3 attempts"):
        client.search("cat:cs.AI")
    assert len(requests) == 3


def test_client_error_is_not_retried_and_explains_why():
    client, requests, _ = make_client(
        [httpx.Response(400, text=ERROR_FEED, headers={"Content-Type": "application/atom+xml; charset=utf-8"})]
    )

    with pytest.raises(ArxivAPIError, match="incorrect id format"):
        client.search("id:1234")
    assert len(requests) == 1


def test_respects_retry_after():
    client, _, sleeps = make_client([httpx.Response(429, headers={"Retry-After": "10"}), httpx.Response(200, text=FEED)])

    client.search("cat:cs.AI")

    assert 10.0 in sleeps


def test_fetch_by_date_pages_until_total():
    # The fixture says total=3 and holds 2 valid papers; with 2 per page that's pages at start=0 and start=2.
    client, requests, _ = make_client([httpx.Response(200, text=FEED)] * 2, max_results=2)

    papers = client.fetch_by_submitted_date(date(2026, 10, 1), date(2026, 10, 2))

    assert [r.url.params["start"] for r in requests] == ["0", "2"]
    assert len(papers) == 4
    assert "submittedDate:[202610010000 TO 202610022359]" in requests[0].url.params["search_query"]


def test_fetch_by_date_stops_on_empty_page():
    empty = FEED.split("<entry>")[0] + "</feed>"  # same header (total=3), no entries
    client, requests, _ = make_client([httpx.Response(200, text=empty)], max_results=2)

    assert client.fetch_by_submitted_date(date(2026, 10, 1), date(2026, 10, 1)) == []
    assert len(requests) == 1


def test_download_pdf_uses_export_host_and_returns_bytes():
    client, requests, _ = make_client([httpx.Response(200, content=b"%PDF-1.5 ...")])

    assert client.download_pdf("https://arxiv.org/pdf/1810.04805v2", max_bytes=1000) == b"%PDF-1.5 ..."
    assert requests[0].url.host == "export.arxiv.org"


def test_download_pdf_rejects_too_large():
    client, _, _ = make_client([httpx.Response(200, content=b"%PDF-" + b"x" * 2000)])

    with pytest.raises(PdfTooLargeError):
        client.download_pdf("https://arxiv.org/pdf/1810.04805v2", max_bytes=1000)


def test_download_pdf_rejects_html_served_as_200():
    client, _, _ = make_client([httpx.Response(200, text="<html>PDF unavailable</html>", headers={"Content-Type": "text/html"})])

    with pytest.raises(ArxivAPIError, match="Not a PDF"):
        client.download_pdf("https://arxiv.org/pdf/1810.04805v2", max_bytes=1000)


def test_pdf_404_reports_reason_not_xml_error():
    client, requests, _ = make_client([httpx.Response(404, text="<html>Not found</html>", headers={"Content-Type": "text/html"})])

    with pytest.raises(ArxivAPIError, match="Not Found"):
        client.download_pdf("https://arxiv.org/pdf/0000.00000v1", max_bytes=1000)
    assert len(requests) == 1  # 404 is not retried
