import argparse
import logging
from datetime import date

from src.config import get_settings
from src.db.database import Database
from src.models import create_tables
from src.services.arxiv.client import ArxivClient
from src.services.ingestion import ingest_metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch arXiv metadata for a date range and save it.")
    parser.add_argument("--from", dest="from_date", type=date.fromisoformat, required=True, help="YYYY-MM-DD")
    parser.add_argument("--to", dest="to_date", type=date.fromisoformat, help="YYYY-MM-DD (defaults to --from)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    settings = get_settings()
    database = Database(settings)
    database.startup()
    assert database.engine is not None  # set by startup(); narrows Engine | None for mypy
    create_tables(database.engine)
    try:
        with ArxivClient(settings.arxiv) as client:
            ingest_metadata(client, database, args.from_date, args.to_date or args.from_date)
    finally:
        database.teardown()


if __name__ == "__main__":
    main()
