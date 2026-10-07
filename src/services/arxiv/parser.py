import logging
import re
import xml.etree.ElementTree as ET

from pydantic import ValidationError
from src.schemas.arxiv import ArxivPaper
from src.services.arxiv.exceptions import ArxivParseError

logger = logging.getLogger(__name__)

# Fixed by the Atom / OpenSearch formats arXiv uses, so these are constants, not settings.
NS = {
    "atom": "http://www.w3.org/2005/Atom",
    "opensearch": "http://a9.com/-/spec/opensearch/1.1/",
}


def parse_feed(xml_text: str) -> tuple[list[ArxivPaper], int]:
    """Return (papers, total_results). Malformed entries are skipped; a broken feed raises."""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as e:
        raise ArxivParseError(f"arXiv returned invalid XML: {e}") from e

    total = int(root.findtext("opensearch:totalResults", default="0", namespaces=NS))

    papers: list[ArxivPaper] = []
    for entry in root.findall("atom:entry", NS):
        entry_id = entry.findtext("atom:id", default="", namespaces=NS)

        # arXiv reports query errors as a feed with a single error entry.
        if "/api/errors" in entry_id:
            raise ArxivParseError(f"arXiv API error: {_clean(entry.findtext('atom:summary', namespaces=NS))}")

        try:
            papers.append(_parse_entry(entry))
        except ValidationError as e:
            logger.warning("Skipping malformed arXiv entry %s: %s", entry_id or "<no id>", e)

    return papers, total


def _parse_entry(entry: ET.Element) -> ArxivPaper:
    abs_url = entry.findtext("atom:id", default="", namespaces=NS)
    pdf_url = next(
        (link.get("href") for link in entry.findall("atom:link", NS) if link.get("type") == "application/pdf"),
        None,
    )

    # Raw values (possibly None/"") are validated by ArxivPaper; invalid entries raise ValidationError.
    return ArxivPaper.model_validate(
        {
            "arxiv_id": _strip_version(abs_url.partition("/abs/")[2]),
            "title": _clean(entry.findtext("atom:title", namespaces=NS)),
            "authors": [_clean(author.findtext("atom:name", namespaces=NS)) for author in entry.findall("atom:author", NS)],
            "abstract": _clean(entry.findtext("atom:summary", namespaces=NS)),
            "categories": [term for category in entry.findall("atom:category", NS) if (term := category.get("term"))],
            "published_date": entry.findtext("atom:published", namespaces=NS),
            "pdf_url": pdf_url,
        }
    )


def _strip_version(arxiv_id: str) -> str:
    return re.sub(r"v\d+$", "", arxiv_id)


def _clean(text: str | None) -> str:
    return " ".join((text or "").split())
