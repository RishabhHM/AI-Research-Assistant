import logging
from datetime import UTC, date, datetime, timedelta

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


def resolve_window(
    target_date: str | None, logical_date: datetime | None, now: datetime, lookback_days: int
) -> tuple[date, date]:
    """Which submission dates (inclusive, UTC) a run should fetch.

    - target_date given (backfilling one day): just that day.
    - otherwise: the `lookback_days` before the run's logical date, up to it. arXiv only shows a paper once it's
      announced (up to ~3 days after submission over a weekend), so overlapping windows are what prevent gaps.
      Manual runs without a logical date use `now`.
    """
    if target_date:
        day = date.fromisoformat(target_date)
        return day, day
    anchor = (logical_date or now).astimezone(UTC).date()
    return anchor - timedelta(days=lookback_days), anchor
