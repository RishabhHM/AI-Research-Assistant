import logging
from datetime import date

from src.db.database import Database
from src.repositories.paper import PaperRepository
from src.schemas.paper import PaperCreate
from src.services.arxiv.client import ArxivClient

logger = logging.getLogger(__name__)


def ingest_metadata(client: ArxivClient, database: Database, from_date: date, to_date: date) -> int:
    """Fetch papers submitted in the date range and upsert their metadata. Returns papers saved."""
    papers = client.fetch_by_submitted_date(from_date, to_date)
    with database.get_session() as session:
        saved = PaperRepository(session).upsert_many([PaperCreate(**paper.model_dump()) for paper in papers])
    logger.info("Saved metadata for %d papers (%s to %s)", saved, from_date, to_date)
    return saved
