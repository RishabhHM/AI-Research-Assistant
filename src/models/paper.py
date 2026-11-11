import uuid
from datetime import datetime
from enum import StrEnum

from sqlalchemy import CheckConstraint, DateTime, Integer, String, Text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column
from src.db.base import Base, TimestampMixin


class PdfStatus(StrEnum):
    pending = "pending"
    parsed = "parsed"
    failed = "failed"
    skipped = "skipped"  # e.g. too large; not worth retrying


class Paper(TimestampMixin, Base):
    __tablename__ = "papers"
    __table_args__ = (CheckConstraint(f"pdf_status IN ({', '.join(repr(s.value) for s in PdfStatus)})", name="pdf_status"),)

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    arxiv_id: Mapped[str] = mapped_column(String, unique=True, index=True)
    title: Mapped[str] = mapped_column(String)
    authors: Mapped[list[str]] = mapped_column(JSONB)
    abstract: Mapped[str] = mapped_column(Text)
    categories: Mapped[list[str]] = mapped_column(JSONB)
    published_date: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    pdf_url: Mapped[str] = mapped_column(String)

    # PDF processing
    pdf_status: Mapped[str] = mapped_column(String(16), server_default=PdfStatus.pending.value, index=True)
    pdf_attempts: Mapped[int] = mapped_column(Integer, server_default="0")
    pdf_error: Mapped[str | None] = mapped_column(Text)
    pdf_processed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    parser_version: Mapped[str | None] = mapped_column(String)
    sections: Mapped[list[dict] | None] = mapped_column(JSONB, deferred=True)

    # Search index sync: the updated_at of the version now in OpenSearch (NULL = never indexed).
    indexed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
