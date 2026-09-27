import logging

from sqlalchemy import Engine
from src.db.base import Base
from src.models.paper import Paper

logger = logging.getLogger(__name__)

__all__ = ["Paper", "create_tables"]


def create_tables(engine: Engine) -> None:
    """
    Create any missing tables.
    Future : Replaced by Alembic migrations later.
    """
    Base.metadata.create_all(bind=engine)
    logger.info("Tables ready: %s", ", ".join(Base.metadata.tables))
