from pathlib import Path

import pytest
from src.services.arxiv.exceptions import ArxivParseError
from src.services.arxiv.parser import parse_feed

FEED = (Path(__file__).parent / "fixtures" / "arxiv_feed.xml").read_text()


def test_parses_valid_entries_and_total():
    papers, total = parse_feed(FEED)

    assert total == 3  # arXiv's count, including the entry we skip
    assert {p.arxiv_id for p in papers} == {"1810.04805", "cs/0112017"}


def test_id_drops_version_but_pdf_url_keeps_it():
    papers, _ = parse_feed(FEED)
    bert = next(p for p in papers if p.arxiv_id == "1810.04805")

    assert bert.pdf_url == "https://arxiv.org/pdf/1810.04805v2"


def test_text_is_whitespace_cleaned():
    papers, _ = parse_feed(FEED)

    for p in papers:
        assert "\n" not in p.abstract and "  " not in p.abstract


def test_entry_without_pdf_is_skipped_with_warning(caplog):
    parse_feed(FEED)

    assert "1706.03762" in caplog.text


def test_invalid_xml_raises():
    with pytest.raises(ArxivParseError, match="invalid XML"):
        parse_feed("<html>Service Unavailable</html")


def test_api_error_entry_raises():
    error_feed = """<feed xmlns="http://www.w3.org/2005/Atom">
      <entry><id>http://arxiv.org/api/errors#incorrect_id_format</id>
      <summary>incorrect id format for 1234</summary></entry></feed>"""

    with pytest.raises(ArxivParseError, match="incorrect id format"):
        parse_feed(error_feed)
