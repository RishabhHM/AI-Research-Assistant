from pathlib import Path

import pytest
from src.services.arxiv.parser import ArxivParseError, parse_feed

FEED = (Path(__file__).parent / "fixtures" / "arxiv_feed.xml").read_text()

ERROR_FEED = """<?xml version='1.0' encoding='UTF-8'?>
<feed xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/" xmlns="http://www.w3.org/2005/Atom">
  <opensearch:totalResults>1</opensearch:totalResults>
  <entry>
    <id>https://arxiv.org/api/errors#max_results_must_be_non-negative</id>
    <title>Error</title>
    <summary>max_results must be non-negative</summary>
  </entry>
</feed>"""


def test_parses_a_normal_entry():
    papers, _ = parse_feed(FEED)
    paper = papers[0]

    assert paper.arxiv_id == "1810.04805"  # version stripped
    assert paper.title == "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding"
    assert "\n" not in paper.abstract
    assert "modifications. BERT is conceptually simple" in paper.abstract  # wrapped line joined with one space
    assert paper.authors == ["Jacob Devlin", "Ming-Wei Chang", "Kenton Lee", "Kristina Toutanova"]
    assert paper.categories == ["cs.CL"]
    assert paper.published_date.isoformat() == "2018-10-11T00:50:01+00:00"
    assert paper.pdf_url == "https://arxiv.org/pdf/1810.04805v2"


def test_keeps_old_style_ids_intact():
    papers, _ = parse_feed(FEED)
    assert papers[1].arxiv_id == "cs/0112017"
    assert papers[1].abstract.startswith("With the increasing")  # leading spaces trimmed


def test_skips_malformed_entries_and_reads_total():
    papers, total = parse_feed(FEED)
    assert [p.arxiv_id for p in papers] == ["1810.04805", "cs/0112017"]  # entry without a PDF link skipped
    assert total == 3  # read from the feed header, not counted from the parsed papers


def test_raises_on_api_error_feed():
    with pytest.raises(ArxivParseError, match="max_results must be non-negative"):
        parse_feed(ERROR_FEED)


def test_raises_on_invalid_xml():
    with pytest.raises(ArxivParseError):
        parse_feed("not xml")
