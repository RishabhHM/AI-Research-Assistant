from datetime import datetime

from airflow.sdk import Param, dag, task


@dag(
    dag_id="arxiv_ingestion",
    schedule=None,  # manual for now; 2C adds the daily schedule and an overlapping date window
    start_date=datetime(2026, 1, 1),
    catchup=False,
    tags=["stage2", "arxiv"],
    params={
        "target_date": Param(None, type=["null", "string"], format="date", description="YYYY-MM-DD; empty = yesterday (UTC)"),
    },
)
def arxiv_ingestion():
    @task
    def ingest_metadata() -> dict:
        from datetime import UTC, date, timedelta

        from airflow.sdk import get_current_context
        from src.config import get_settings
        from src.db.database import Database
        from src.models import create_tables
        from src.services.arxiv.client import ArxivClient
        from src.services.ingestion import ingest_metadata as ingest

        target_date = get_current_context()["params"]["target_date"]
        day = date.fromisoformat(target_date) if target_date else datetime.now(UTC).date() - timedelta(days=1)

        settings = get_settings()
        database = Database(settings)
        database.startup()
        create_tables(database.engine)
        try:
            with ArxivClient(settings.arxiv) as client:
                saved = ingest(client, database, day, day)
        finally:
            database.teardown()
        return {"date": day.isoformat(), "papers_saved": saved}

    ingest_metadata()


arxiv_ingestion()
