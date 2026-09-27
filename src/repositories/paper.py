from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session
from src.models.paper import Paper
from src.schemas.paper import PaperCreate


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
