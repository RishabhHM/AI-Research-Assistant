from datetime import UTC, datetime

from src.config import get_settings
from src.db.database import Database
from src.models import create_tables
from src.repositories.paper import PaperRepository
from src.schemas.paper import PaperCreate


def main() -> None:
    database = Database(get_settings())
    database.startup()
    assert database.engine is not None  # set by startup(); narrows Engine | None for mypy
    create_tables(database.engine)
    try:
        with database.get_session() as session:
            paper = PaperRepository(session).upsert(
                PaperCreate(
                    arxiv_id="1706.03762",
                    title="Attention Is All You Need",
                    authors=["Ashish Vaswani", "Noam Shazeer", "Niki Parmar", "Jakob Uszkoreit"],
                    abstract="The dominant sequence transduction models are based on complex recurrent or convolutional neural networks...",
                    categories=["cs.CL", "cs.LG"],
                    published_date=datetime(2017, 6, 12, tzinfo=UTC),
                    pdf_url="https://arxiv.org/pdf/1706.03762",
                )
            )
            print(f"Saved {paper.arxiv_id}: {paper.title} (id={paper.id})")
    finally:
        database.teardown()


if __name__ == "__main__":
    main()
