import logging
from collections.abc import Generator
from contextlib import contextmanager

from sqlalchemy import Engine, create_engine, text
from sqlalchemy.orm import Session, sessionmaker
from src.config import Settings
from src.db.base import Base

logger = logging.getLogger(__name__)


class Database:
    """
    Owns the SQLAlchemy engine and hands out sessions.
    """

    def __init__(self, settings: Settings):
        self.settings = settings
        self.engine: Engine | None = None
        self.session_factory: sessionmaker[Session] | None = None

    def startup(self) -> None:
        """
        Initialize the database connection
        """
        try:
            logger.info(
                f"Attempting to connect to PostgreSQL at: {self.settings.postgres_database_url.split('@')[1] if '@' in self.settings.postgres_database_url else 'localhost'}"
            )

            # fmt: skip
            self.engine = create_engine(
                self.settings.postgres_database_url,
                echo=self.settings.postgres_echo_sql,
                pool_size=self.settings.postgres_pool_size,
                max_overflow=self.settings.postgres_max_overflow,
                pool_pre_ping=True,  # check a pooled connection is alive before using it
            )

            self.session_factory = sessionmaker(bind=self.engine, expire_on_commit=False)

            # Test the connection
            assert self.engine is not None
            with self.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
                logger.info("Database connection test successful")

            Base.metadata.create_all(bind=self.engine)
            logger.info("Tables ready: %s", ", ".join(Base.metadata.tables))

            logger.info("PostgreSQL database initialized successfully")
            logger.info(f"Database: {self.engine.url.database}")
            logger.info("Database connection established")

        except Exception as e:
            logger.error(f"Failed to initialize PostgreSQL database: {e}")
            raise

    def teardown(self) -> None:
        """
        Close the batabase connection
        """
        if self.engine:
            self.engine.dispose()
            logger.info("PostgreSQL database connections closed")

    @contextmanager
    def get_session(self) -> Generator[Session, None, None]:
        """
        Get a database session
        """
        if not self.session_factory:
            raise RuntimeError("Database not initialized. Call startup() first.")

        session = self.session_factory()
        try:
            yield session
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()
