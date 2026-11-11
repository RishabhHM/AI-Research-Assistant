"""Copy papers from Postgres (the source of truth) into the search index."""

import logging
from dataclasses import dataclass, field
from typing import Any

from src.db.database import Database
from src.models.paper import Paper
from src.repositories.paper import PaperRepository
from src.services.opensearch.client import OpenSearchClient

logger = logging.getLogger(__name__)


@dataclass
class IndexingReport:
    indexed: int = 0
    failed: dict[str, str] = field(default_factory=dict)  # arxiv_id -> reason


def paper_to_document(paper: Paper) -> dict[str, Any]:
    """The search document for a paper: exactly the fields in the index mapping, which is strict."""
    return {
        "arxiv_id": paper.arxiv_id,
        "title": paper.title,
        "abstract": paper.abstract,
        "authors": paper.authors,
        "categories": paper.categories,
        "published_date": paper.published_date.isoformat(),
        "pdf_url": paper.pdf_url,
    }


def index_pending_papers(database: Database, search: OpenSearchClient, batch_size: int) -> IndexingReport:
    """
    Index every paper that is missing from the index or has changed since, batch by batch.

    Stops when the queue is empty or a batch makes no progress (only failing papers left): they stay
    queued for the next run instead of looping forever. Raises if papers were waiting and none could be indexed.
    """
    search.ensure_index()
    report = IndexingReport()
    while True:
        with database.get_session() as session:
            repo = PaperRepository(session)
            batch = repo.get_papers_to_index(batch_size)
            if not batch:
                break
            indexed_ids, failed = search.bulk_index([paper_to_document(p) for p in batch])
            marked = repo.mark_indexed([p for p in batch if p.arxiv_id in indexed_ids])
        report.indexed += len(indexed_ids)
        report.failed.update(failed)
        logger.info("Indexed %d papers (%d marked, %d failed)", len(indexed_ids), marked, len(failed))
        if marked == 0:
            break
    search.refresh()

    if report.failed and report.indexed == 0:
        raise RuntimeError(f"No papers could be indexed; {len(report.failed)} failed, e.g. {next(iter(report.failed.items()))}")
    return report
