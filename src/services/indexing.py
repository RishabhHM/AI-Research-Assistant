"""Copy papers from Postgres (the source of truth) into the search index."""

import logging
from dataclasses import dataclass, field
from typing import Any

from src.db.database import Database
from src.models.paper import Paper
from src.repositories.paper import PaperRepository
from src.services.opensearch.client import OpenSearchClient
from src.services.opensearch.index import new_index_name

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


@dataclass
class RebuildReport:
    index: str
    copied: int
    replaced: list[str]
    requeued: int
    caught_up: int


def rebuild_index(database: Database, search: OpenSearchClient, batch_size: int, keep_old: bool = False) -> RebuildReport:
    """
    Build a new index from every paper in Postgres, then move the alias to it in one atomic step.

    Search keeps using the old index until the swap, so there is no downtime. If anything fails before the
    swap, the new index is deleted and the live one is untouched. Papers that changed during the copy may
    have gone to the old index, so they are queued again and indexed into the new one.
    """
    with database.get_session() as session:
        started = PaperRepository(session).database_now()

    new_index = new_index_name(search.alias)
    search.create_index(new_index)
    copied = 0
    try:
        after: str | None = None
        while True:
            with database.get_session() as session:
                documents = [paper_to_document(p) for p in PaperRepository(session).get_papers_page(after, batch_size)]
            if not documents:
                break
            _, failed = search.bulk_index(documents, index=new_index)
            if failed:  # a rebuild must be complete before it goes live
                raise RuntimeError(f"{len(failed)} papers failed to index, e.g. {next(iter(failed.items()))}")
            copied += len(documents)
            after = documents[-1]["arxiv_id"]
        search.refresh(new_index)
        in_index = search.count(new_index)
        if in_index != copied:  # verify what landed, not what was sent, before going live
            raise RuntimeError(f"{new_index} holds {in_index} documents but {copied} were copied")
    except Exception:
        search.delete_index(new_index)
        raise

    replaced = search.point_alias_to(new_index)
    with database.get_session() as session:
        requeued = PaperRepository(session).requeue_changed_since(started)
    caught_up = index_pending_papers(database, search, batch_size).indexed
    if not keep_old:
        for name in replaced:
            search.delete_index(name)
    logger.info("Rebuilt %s with %d papers; replaced %s", new_index, copied, replaced or "nothing")
    return RebuildReport(index=new_index, copied=copied, replaced=replaced, requeued=requeued, caught_up=caught_up)
