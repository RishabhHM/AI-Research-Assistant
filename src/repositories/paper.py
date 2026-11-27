from datetime import datetime
from typing import cast
from uuid import UUID

from sqlalchemy import Table, bindparam, case, func, or_, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session, undefer
from src.models.paper import Paper, PdfStatus
from src.schemas.paper import PaperCreate

# Metadata that comes from arXiv. Re-fetching a paper refreshes these and nothing else,
# so columns we fill in ourselves are never overwritten by an ingestion run.
ARXIV_METADATA_COLUMNS = ("title", "authors", "abstract", "categories", "published_date", "pdf_url")


def _needs_indexing():
    """Never indexed, or changed since the version that is in the index."""
    return or_(Paper.indexed_at.is_(None), Paper.indexed_at < Paper.updated_at)


class PaperRepository:
    """
    All database access for papers. Endpoints and DAGs call this; they never write SQL themselves.
    """

    def __init__(self, session: Session):
        self.session = session

    def get_by_id(self, paper_id: UUID) -> Paper | None:
        return self.session.get(Paper, paper_id)

    def get_by_arxiv_id(self, arxiv_id: str, with_sections: bool = False) -> Paper | None:
        stmt = select(Paper).where(Paper.arxiv_id == arxiv_id)
        if with_sections:
            stmt = stmt.options(undefer(Paper.sections))  # load the deferred column in the same query
        return self.session.scalar(stmt)

    def get_all(self, limit: int = 100, offset: int = 0, pdf_status: PdfStatus | None = None) -> list[Paper]:
        stmt = select(Paper).order_by(Paper.published_date.desc()).limit(limit).offset(offset)
        if pdf_status is not None:
            stmt = stmt.where(Paper.pdf_status == pdf_status)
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
        """
        Insert new papers and refresh metadata of existing ones, in one statement.

        If a paper's PDF version changed (new pdf_url), its PDF is queued for parsing again.
        """
        # Postgres rejects a batch that touches the same row twice; the last copy wins.
        unique = {paper.arxiv_id: paper for paper in papers}
        if not unique:
            return 0

        stmt = insert(Paper).values([paper.model_dump() for paper in unique.values()])
        # Inside ON CONFLICT, Paper.<column> is the stored row and stmt.excluded.<column> is the incoming one.
        # pdf_url carries the arXiv version (…v2), so a different URL means a new version of the paper.
        new_version = Paper.pdf_url != stmt.excluded.pdf_url
        stmt = stmt.on_conflict_do_update(
            index_elements=[Paper.arxiv_id],
            set_={
                **{column: stmt.excluded[column] for column in ARXIV_METADATA_COLUMNS},
                "pdf_status": case((new_version, PdfStatus.pending.value), else_=Paper.pdf_status),
                "pdf_attempts": case((new_version, 0), else_=Paper.pdf_attempts),
                "updated_at": func.now(),
            },
        )
        self.session.execute(stmt)
        self.session.commit()
        return len(unique)

    def get_pending_pdfs(self, limit: int, max_attempts: int) -> list[Paper]:
        """Papers whose PDF still needs parsing: new ones, and failures with attempts left. Newest first."""
        stmt = (
            select(Paper)
            .where(Paper.pdf_status.in_([PdfStatus.pending, PdfStatus.failed]), Paper.pdf_attempts < max_attempts)
            .order_by(Paper.published_date.desc())
            .limit(limit)
        )
        return list(self.session.scalars(stmt))

    def get_papers_to_index(self, limit: int) -> list[Paper]:
        """Papers whose search document is missing or stale: never indexed, or changed since. Oldest change first."""
        stmt = select(Paper).where(_needs_indexing()).order_by(Paper.updated_at).limit(limit).options(undefer(Paper.sections))
        return list(self.session.scalars(stmt))

    def get_papers_page(self, after_arxiv_id: str | None, limit: int) -> list[Paper]:
        """All papers in arxiv_id order, one page at a time. Keyset paging: stable and fast, unlike OFFSET."""
        stmt = select(Paper).order_by(Paper.arxiv_id).limit(limit).options(undefer(Paper.sections))
        if after_arxiv_id is not None:
            stmt = stmt.where(Paper.arxiv_id > after_arxiv_id)
        return list(self.session.scalars(stmt))

    def database_now(self) -> datetime:
        """The database's clock, which updated_at also uses (the app's clock may differ)."""
        return self.session.execute(select(func.now())).scalar_one()

    def requeue_changed_since(self, since: datetime) -> int:
        """Put papers changed at or after `since` back in the index queue. Returns how many."""
        stmt = update(Paper).where(Paper.updated_at >= since).values(indexed_at=None, updated_at=Paper.updated_at)
        result = self.session.connection().execute(stmt)
        self.session.commit()
        return result.rowcount

    def count_papers_to_index(self) -> int:
        return self.session.scalar(select(func.count()).select_from(Paper).where(_needs_indexing())) or 0

    def mark_indexed(self, papers: list[Paper]) -> int:
        """
        Record that the version of each paper we read is now in the index. Returns how many were marked.

        indexed_at is set to the updated_at we read, not now(), and only if the row still has it: a paper that
        changed while we were indexing keeps a newer updated_at and stays in the queue. updated_at is set to
        itself so its onupdate doesn't fire: bookkeeping is not a change to the paper.
        """
        if not papers:
            return 0
        table = cast(Table, Paper.__table__)  # a declarative model is always backed by a Table
        stmt = (
            update(table)
            .where(table.c.id == bindparam("b_id"), table.c.updated_at == bindparam("b_seen"))
            .values(indexed_at=bindparam("b_seen"), updated_at=table.c.updated_at)
        )
        result = self.session.connection().execute(stmt, [{"b_id": p.id, "b_seen": p.updated_at} for p in papers])
        self.session.commit()
        return result.rowcount

    def mark_pdf_parsed(self, paper_id: UUID, sections: list[dict], parser_version: str) -> None:
        self._update_pdf(paper_id, pdf_status=PdfStatus.parsed, sections=sections, parser_version=parser_version, pdf_error=None)

    def mark_pdf_failed(self, paper_id: UUID, error: str, status: PdfStatus = PdfStatus.failed) -> None:
        self._update_pdf(paper_id, pdf_status=status, pdf_error=error[:2000])

    def _update_pdf(self, paper_id: UUID, **values) -> None:
        stmt = (
            update(Paper)
            .where(Paper.id == paper_id)
            .values(**values, pdf_attempts=Paper.pdf_attempts + 1, pdf_processed_at=func.now(), updated_at=func.now())
        )
        self.session.execute(stmt)
        self.session.commit()

    def pdf_status_counts(self) -> dict[str, int]:
        rows = self.session.execute(select(Paper.pdf_status, func.count()).group_by(Paper.pdf_status))
        return {status: count for status, count in rows.tuples()}

    def count_retries_exhausted(self, max_attempts: int) -> int:
        """Failed PDFs that won't be retried any more: these need a human to look at them."""
        stmt = (
            select(func.count())
            .select_from(Paper)
            .where(Paper.pdf_status == PdfStatus.failed, Paper.pdf_attempts >= max_attempts)
        )
        return self.session.scalar(stmt) or 0

    def stats(self, max_attempts: int) -> dict:
        total, latest = self.session.execute(select(func.count(), func.max(Paper.published_date)).select_from(Paper)).one()
        return {
            "total_papers": total,
            "by_status": self.pdf_status_counts(),
            "retries_exhausted": self.count_retries_exhausted(max_attempts),
            "latest_published_date": latest,
        }
