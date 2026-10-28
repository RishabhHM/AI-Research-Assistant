from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session
from src.models.paper import Paper
from src.schemas.paper import PaperCreate

# Metadata that comes from arXiv. Re-fetching a paper refreshes these and nothing else,
# so columns we fill in ourselves are never overwritten by an ingestion run.
ARXIV_METADATA_COLUMNS = ("title", "authors", "abstract", "categories", "published_date", "pdf_url")


class PaperRepository:
    """
    All database access for papers. Endpoints and DAGs call this; they never write SQL themselves.
    """

    def __init__(self, session: Session):
        self.session = session

    def get_by_id(self, paper_id: UUID) -> Paper | None:
        return self.session.get(Paper, paper_id)

    def get_by_arxiv_id(self, arxiv_id: str) -> Paper | None:
        return self.session.scalar(select(Paper).where(Paper.arxiv_id == arxiv_id))

    def get_all(self, limit: int = 100, offset: int = 0) -> list[Paper]:
        stmt = select(Paper).order_by(Paper.published_date.desc()).limit(limit).offset(offset)
        return list(self.session.scalars(stmt))

    def create(self, data: PaperCreate) -> Paper:
        paper = Paper(**data.model_dump())
        self.session.add(paper)
        self.session.commit()
        self.session.refresh(paper)
        return paper

    def upsert(self, data: PaperCreate) -> Paper:
        paper = self.get_by_arxiv_id(data.arxiv_id)
        if paper is None:
            return self.create(data)
        for key, value in data.model_dump().items():
            setattr(paper, key, value)
        self.session.commit()
        self.session.refresh(paper)
        return paper

    def upsert_many(self, papers: list[PaperCreate]) -> int:
        """Insert new papers and refresh metadata of existing ones, in one statement."""
        # Postgres rejects a batch that touches the same row twice; the last copy wins.
        unique = {paper.arxiv_id: paper for paper in papers}
        if not unique:
            return 0

        stmt = insert(Paper).values([paper.model_dump() for paper in unique.values()])
        stmt = stmt.on_conflict_do_update(
            index_elements=[Paper.arxiv_id],
            set_={**{column: stmt.excluded[column] for column in ARXIV_METADATA_COLUMNS}, "updated_at": func.now()},
        )
        self.session.execute(stmt)
        self.session.commit()
        return len(unique)
