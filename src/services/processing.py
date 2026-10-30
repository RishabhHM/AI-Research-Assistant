import logging
from dataclasses import dataclass
from uuid import UUID

from src.config import PdfSettings
from src.db.database import Database
from src.models.paper import PdfStatus
from src.repositories.paper import PaperRepository
from src.services.arxiv.client import ArxivClient
from src.services.arxiv.exceptions import PdfTooLargeError
from src.services.pdf_cache import PdfCache
from src.services.pdf_parser import DoclingParser

logger = logging.getLogger(__name__)


@dataclass
class ProcessingReport:
    parsed: int = 0
    failed: int = 0
    skipped: int = 0


def process_pending_pdfs(
    client: ArxivClient, cache: PdfCache, parser: DoclingParser, database: Database, settings: PdfSettings, limit: int
) -> ProcessingReport:
    """Download and parse up to `limit` pending PDFs. Each paper succeeds or fails on its own."""
    with database.get_session() as session:
        queue = [(p.id, p.arxiv_id, p.pdf_url) for p in PaperRepository(session).get_pending_pdfs(limit, settings.max_attempts)]
    logger.info("Processing %d PDFs", len(queue))

    report = ProcessingReport()
    for paper_id, arxiv_id, pdf_url in queue:
        try:
            path = cache.get(pdf_url) or cache.put(pdf_url, client.download_pdf(pdf_url, settings.max_size_mb * 1_000_000))
            parsed = parser.parse(path)
        except PdfTooLargeError as e:
            _record_failure(database, paper_id, str(e), PdfStatus.skipped)
            report.skipped += 1
        except Exception as e:  # one paper's failure must not stop the others
            logger.exception("PDF processing failed for %s", arxiv_id)
            _record_failure(database, paper_id, f"{type(e).__name__}: {e}", PdfStatus.failed)
            report.failed += 1
        else:
            with database.get_session() as session:
                sections = [section.model_dump() for section in parsed.sections]
                PaperRepository(session).mark_pdf_parsed(paper_id, sections, parsed.parser_version)
            report.parsed += 1
            logger.info("Parsed %s: %d pages, %d sections", arxiv_id, parsed.pages_parsed, len(parsed.sections))

    logger.info("PDF processing done: %s", report)
    if queue and report.parsed == 0 and report.failed:
        raise RuntimeError(f"All {report.failed} PDFs failed: this looks like a system problem, not bad PDFs (see logs)")
    return report


def _record_failure(database: Database, paper_id: UUID, error: str, status: PdfStatus) -> None:
    with database.get_session() as session:
        PaperRepository(session).mark_pdf_failed(paper_id, error, status)
