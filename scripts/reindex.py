import argparse
import logging

from src.config import get_settings
from src.db.database import Database
from src.models import create_tables
from src.services.indexing import rebuild_index
from src.services.opensearch.client import OpenSearchClient


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild the search index from Postgres and swap it in with no downtime.")
    parser.add_argument("--keep-old", action="store_true", help="Keep the replaced index (to compare, or to swap back)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    settings = get_settings()
    database = Database(settings)
    database.startup()
    assert database.engine is not None  # set by startup(); narrows Engine | None for mypy
    create_tables(database.engine)
    search = OpenSearchClient(settings)
    try:
        print(rebuild_index(database, search, settings.opensearch.bulk_batch_size, keep_old=args.keep_old))
    finally:
        search.close()
        database.teardown()


if __name__ == "__main__":
    main()
