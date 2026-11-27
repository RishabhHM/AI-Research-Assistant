from datetime import datetime, timedelta

from airflow.sdk import Param, dag, task


@dag(
    dag_id="arxiv_ingestion",
    schedule="0 6 * * *",  # daily 06:00 UTC, after arXiv's ~20:00 ET announcement; weekends too (the window makes reruns cheap)
    start_date=datetime(2026, 10, 1),
    catchup=False,
    max_active_runs=1,  # one run at a time: keeps the arXiv rate limit within one process
    dagrun_timeout=timedelta(hours=6),
    default_args={"retries": 2, "retry_delay": timedelta(minutes=30)},
    tags=["arxiv", "search"],
    params={
        "target_date": Param(
            None,
            type=["null", "string"],
            format="date",
            description="YYYY-MM-DD: fetch only this day; empty = the lookback window",
        ),
        "pdf_limit": Param(
            None, type=["null", "integer"], minimum=1, description="PDFs to parse this run; empty = PDF__BATCH_SIZE"
        ),
    },
)
def arxiv_ingestion():
    @task(execution_timeout=timedelta(minutes=30))
    def ingest_metadata() -> dict:
        from datetime import UTC

        from airflow.sdk import get_current_context
        from src.config import get_settings
        from src.db.database import Database
        from src.models import create_tables
        from src.services.arxiv.client import ArxivClient
        from src.services.ingestion import ingest_metadata as ingest
        from src.services.ingestion import resolve_window

        context = get_current_context()
        settings = get_settings()
        from_date, to_date = resolve_window(
            context["params"]["target_date"], context.get("logical_date"), datetime.now(UTC), settings.arxiv.lookback_days
        )

        database = Database(settings)
        database.startup()
        assert database.engine is not None  # set by startup(); narrows Engine | None for mypy
        create_tables(database.engine)
        try:
            with ArxivClient(settings.arxiv) as client:
                saved = ingest(client, database, from_date, to_date)
        finally:
            database.teardown()
        return {"from": from_date.isoformat(), "to": to_date.isoformat(), "papers_saved": saved}

    # The queue doesn't depend on today's ingest, hence all_done. 2 h: embedding runs at ~13k chunks/hour on CPU.
    @task(trigger_rule="all_done", execution_timeout=timedelta(hours=2))
    def index_papers() -> dict:
        from src.config import get_settings
        from src.db.database import Database
        from src.services.embeddings import EmbeddingClient
        from src.services.indexing import PaperIndexer, index_pending_papers
        from src.services.opensearch.client import OpenSearchClient

        settings = get_settings()
        database = Database(settings)
        database.startup()
        search = OpenSearchClient(settings)
        try:
            with EmbeddingClient(settings.ollama_host, settings.embedding) as embedder:
                indexer = PaperIndexer(search, embedder, settings.chunk)
                report = index_pending_papers(database, indexer, settings.opensearch.bulk_batch_size)
        finally:
            search.close()
            database.teardown()
        # Keep the XCom small: counts and a few examples, not every failure reason.
        return {
            "indexed": report.indexed,
            "chunks": report.chunks,
            "failed": len(report.failed),
            "failed_examples": dict(list(report.failed.items())[:5]),
            "rejected": len(report.rejected),  # the model refused their text; they stay queued
            "rejected_examples": dict(list(report.rejected.items())[:5]),
        }

    @task(execution_timeout=timedelta(hours=4))
    def process_pdfs() -> dict:
        from dataclasses import asdict

        from airflow.sdk import get_current_context
        from src.config import get_settings
        from src.db.database import Database
        from src.services.arxiv.client import ArxivClient
        from src.services.pdf_cache import PdfCache
        from src.services.pdf_parser import DoclingParser
        from src.services.processing import process_pending_pdfs

        settings = get_settings()
        database = Database(settings)
        limit = get_current_context()["params"]["pdf_limit"] or settings.pdf.batch_size
        database.startup()
        try:
            with ArxivClient(settings.arxiv) as client:
                parser = DoclingParser(settings.pdf)  # loads the models once for the whole batch
                report = process_pending_pdfs(client, PdfCache(settings.pdf.cache_dir), parser, database, settings.pdf, limit)
        finally:
            database.teardown()
        return asdict(report)

    @task(trigger_rule="all_done")  # clean up even if processing failed
    def prune_pdf_cache() -> dict:
        from datetime import UTC

        from src.config import get_settings
        from src.services.pdf_cache import PdfCache

        settings = get_settings()
        cutoff = datetime.now(UTC) - timedelta(days=settings.pdf.cache_retention_days)
        files, freed = PdfCache(settings.pdf.cache_dir).prune(cutoff)
        return {"files_deleted": files, "mb_freed": round(freed / 1_000_000, 1)}

    @task(trigger_rule="all_done", retries=0)
    def report() -> dict:
        import logging

        from airflow.sdk import get_current_context
        from src.config import get_settings
        from src.db.database import Database
        from src.repositories.paper import PaperRepository

        log = logging.getLogger("arxiv_ingestion.report")
        ti = get_current_context()["ti"]
        # A task only returns a value if it succeeded, so None means it failed (or never ran).
        results = {
            task_id: ti.xcom_pull(task_ids=task_id)
            for task_id in ("ingest_metadata", "index_papers", "process_pdfs", "index_parsed", "prune_pdf_cache")
        }

        settings = get_settings()
        database = Database(settings)
        database.startup()
        try:
            with database.get_session() as session:
                repo = PaperRepository(session)
                by_status = repo.pdf_status_counts()
                exhausted = repo.count_retries_exhausted(settings.pdf.max_attempts)
                unindexed = repo.count_papers_to_index()
        finally:
            database.teardown()

        metadata, pdfs, cache = results["ingest_metadata"], results["process_pdfs"], results["prune_pdf_cache"]
        log.info("=== arXiv ingestion report ===")
        log.info(
            "Metadata: %s", f"{metadata['papers_saved']} papers, {metadata['from']} to {metadata['to']}" if metadata else "FAILED"
        )
        log.info("Search index: %s", results["index_papers"] or "FAILED")
        log.info("PDFs this run: %s", pdfs or "FAILED")
        log.info("Search index after PDFs: %s; papers still waiting: %d", results["index_parsed"] or "FAILED", unindexed)
        log.info("Cache: %s", cache or "FAILED")
        log.info("Queue: %s; retries exhausted: %d", by_status, exhausted)

        failed = [task_id for task_id, result in results.items() if result is None]
        if failed:
            raise RuntimeError(f"Run incomplete, failed tasks: {', '.join(failed)} (see the report above)")
        return {**results, "queue": by_status, "retries_exhausted": exhausted, "unindexed": unindexed}

    metadata = ingest_metadata()
    indexed = index_papers()
    pdfs = process_pdfs()
    # Same task again once PDFs are parsed, so their section chunks are searchable today, not after tomorrow's run.
    # The queue makes a second pass cheap; waiting for the first pass keeps two indexers off the same papers.
    indexed_parsed = index_papers.override(task_id="index_parsed")()
    metadata >> [indexed, pdfs]
    [indexed, pdfs] >> indexed_parsed
    [indexed_parsed, pdfs >> prune_pdf_cache()] >> report()


arxiv_ingestion()
