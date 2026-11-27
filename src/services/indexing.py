"""Copy papers from Postgres (the source of truth) into the search indices: one document per paper, plus its chunks with vectors."""

import logging
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from src.config import ChunkSettings
from src.db.database import Database
from src.models.paper import Paper
from src.repositories.paper import PaperRepository
from src.services.chunking import Chunk, chunk_paper
from src.services.embeddings import EmbeddingClient, EmbeddingError, EmbeddingUnavailable
from src.services.opensearch.client import OpenSearchClient

logger = logging.getLogger(__name__)


@dataclass
class IndexingReport:
    indexed: int = 0  # papers whose document and every chunk went in
    chunks: int = 0
    failed: dict[str, str] = field(default_factory=dict)  # arxiv_id -> reason OpenSearch refused a document
    rejected: dict[str, str] = field(default_factory=dict)  # arxiv_id -> reason the embedding model refused its text


def paper_to_document(paper: Paper) -> dict[str, Any]:
    """The search document for a paper: exactly the fields in the index mapping, which is strict."""
    return {
        "arxiv_id": paper.arxiv_id,
        "title": paper.title,
        "abstract": paper.abstract,
        "authors": paper.authors,
        "categories": paper.categories,
        "published_date": paper.published_date.isoformat(),
        "pdf_url": paper.pdf_url,
    }


def embedding_text(title: str, chunk: Chunk) -> str:
    """What gets embedded: the paper title and section as a header, so a chunk's vector carries its context."""
    return f"{title}\n{chunk.section}\n\n{chunk.text}"


def chunk_to_document(paper: Paper, chunk: Chunk, vector: list[float]) -> dict[str, Any]:
    """The search document for a chunk: its text and vector plus its paper's fields, so filters work in a vector search."""
    return {
        "chunk_id": f"{paper.arxiv_id}-{chunk.index}",
        "arxiv_id": paper.arxiv_id,
        "chunk_index": chunk.index,
        "section": chunk.section,
        "text": chunk.text,  # plain: the title has its own field, the header is only for the vector
        "title": paper.title,
        "authors": paper.authors,
        "categories": paper.categories,
        "published_date": paper.published_date.isoformat(),
        "pdf_url": paper.pdf_url,
        "embedding": vector,
    }


@dataclass
class _Documents:
    papers: list[dict[str, Any]]
    chunks: list[dict[str, Any]]
    rejected: dict[str, str]  # papers whose chunks the embedding model refused


@dataclass
class WriteResult:
    indexed: set[str]  # papers whose document and every chunk went in
    failed: dict[str, str]  # OpenSearch refused a document: a bug or mapping problem, so it counts against the run
    rejected: dict[str, str]  # the model refused the text: a problem with that paper's data, reported and left queued
    chunks: int


class PaperIndexer:
    """Turns papers into search documents (chunking and embedding them) and writes them to both indices."""

    def __init__(self, search: OpenSearchClient, embedder: EmbeddingClient, chunk_settings: ChunkSettings):
        self.search = search
        self._embedder = embedder
        self._chunk_settings = chunk_settings

    def write(
        self, papers: list[Paper], paper_index: str | None = None, chunk_index: str | None = None, delete_stale: bool = True
    ) -> WriteResult:
        """
        Index each paper's document and chunks (through the aliases unless indices are named).

        A paper counts as indexed only if its document and every chunk went in: both indices share one queue,
        so a half-indexed paper stays queued. A rejected paper is written to neither index, so its previous
        version stays searchable.
        """
        docs = self.build(papers)
        indexed, failed = self.search.bulk_index(docs.papers, index=paper_index)
        chunks_in, chunks_failed = self.search.bulk_index(
            docs.chunks, index=chunk_index or self.search.chunks.alias, id_field="chunk_id"
        )
        owner = {doc["chunk_id"]: doc["arxiv_id"] for doc in docs.chunks}
        for chunk_id, reason in chunks_failed.items():
            failed.setdefault(owner[chunk_id], f"chunk {chunk_id}: {reason}")
        if delete_stale:
            self.search.delete_stale_chunks(dict(Counter(owner.values())), index=chunk_index)
        return WriteResult(indexed=indexed - failed.keys(), failed=failed, rejected=docs.rejected, chunks=len(chunks_in))

    def build(self, papers: list[Paper]) -> _Documents:
        chunks = {p.arxiv_id: chunk_paper(p.title, p.abstract, p.sections, self._chunk_settings) for p in papers}
        vectors, rejected = self._embed({p.arxiv_id: [embedding_text(p.title, c) for c in chunks[p.arxiv_id]] for p in papers})
        ok = [p for p in papers if p.arxiv_id in vectors]
        return _Documents(
            papers=[paper_to_document(p) for p in ok],
            chunks=[
                chunk_to_document(p, chunk, vector)
                for p in ok
                for chunk, vector in zip(chunks[p.arxiv_id], vectors[p.arxiv_id], strict=True)
            ],
            rejected=rejected,
        )

    def _embed(self, texts: dict[str, list[str]]) -> tuple[dict[str, list[list[float]]], dict[str, str]]:
        """
        Embed papers in groups of about one request each. If Ollama rejects a group (e.g. a chunk too long for the
        model), only that group is retried paper by paper: one bad paper fails alone, and the vectors of groups
        that already succeeded are kept instead of being computed again.
        """
        vectors: dict[str, list[list[float]]] = {}
        rejected: dict[str, str] = {}
        group: list[str] = []
        size = 0
        for arxiv_id, paper_texts in texts.items():
            group.append(arxiv_id)
            size += len(paper_texts)
            if size >= self._embedder.batch_size:
                self._embed_group(group, texts, vectors, rejected)
                group, size = [], 0
        if group:
            self._embed_group(group, texts, vectors, rejected)
        return vectors, rejected

    def _embed_group(
        self, group: list[str], texts: dict[str, list[str]], vectors: dict[str, list[list[float]]], rejected: dict[str, str]
    ) -> None:
        try:
            flat = self._embedder.embed_documents([text for arxiv_id in group for text in texts[arxiv_id]])
        except EmbeddingUnavailable:
            raise  # Ollama is down: retrying paper by paper would only wait out each timeout
        except EmbeddingError as e:
            if len(group) == 1:
                rejected[group[0]] = f"embedding: {e}"
                return
            logger.warning("Ollama rejected a group of %d papers (%s); retrying them one by one", len(group), e)
            for arxiv_id in group:
                self._embed_group([arxiv_id], texts, vectors, rejected)
            return
        start = 0
        for arxiv_id in group:
            vectors[arxiv_id] = flat[start : start + len(texts[arxiv_id])]
            start += len(texts[arxiv_id])


def index_pending_papers(database: Database, indexer: PaperIndexer, batch_size: int) -> IndexingReport:
    """
    Index every paper that is missing from the indices or has changed since, batch by batch.

    Stops when the queue is empty or a batch makes no progress (only failing papers left): they stay
    queued for the next run instead of looping forever. Raises if OpenSearch refused documents and nothing could be
    indexed (something systematic, like a mapping problem). Papers the model rejected are reported, not raised:
    one bad paper left alone in the queue must not turn every run red.
    """
    search = indexer.search
    search.ensure_index(search.papers)
    search.ensure_index(search.chunks)
    report = IndexingReport()
    while True:
        with database.get_session() as session:
            batch = PaperRepository(session).get_papers_to_index(batch_size)
        if not batch:
            break
        result = indexer.write(batch)  # outside any session: embedding a batch takes minutes
        with database.get_session() as session:
            marked = PaperRepository(session).mark_indexed([p for p in batch if p.arxiv_id in result.indexed])
        report.indexed += len(result.indexed)
        report.chunks += result.chunks
        report.failed.update(result.failed)
        report.rejected.update(result.rejected)
        logger.info(
            "Indexed %d papers, %d chunks (%d marked, %d failed, %d rejected by the model)",
            len(result.indexed),
            result.chunks,
            marked,
            len(result.failed),
            len(result.rejected),
        )
        if marked == 0:
            break
    search.refresh(search.papers.alias)
    search.refresh(search.chunks.alias)

    if report.failed and report.indexed == 0:
        raise RuntimeError(f"No papers could be indexed; {len(report.failed)} failed, e.g. {next(iter(report.failed.items()))}")
    return report


@dataclass
class RebuildReport:
    indices: list[str]
    papers: int
    chunks: int
    rejected: dict[str, str]  # left out: the model refused their text (their old documents are gone with the old index)
    replaced: list[str]
    requeued: int
    caught_up: int


def rebuild_index(database: Database, indexer: PaperIndexer, batch_size: int, keep_old: bool = False) -> RebuildReport:
    """
    Build new paper and chunk indices from every paper in Postgres, then move both aliases to them.

    Both are rebuilt together because they share one sync queue. Search keeps using the old indices until the
    swap, so there is no downtime. If OpenSearch refuses a document, or anything else fails before the swap, the
    new indices are deleted and the live ones are untouched. Papers the model rejects are left out and reported:
    one bad paper must not block every rebuild. Papers that changed during the copy may have gone to the old indices, so they are queued
    again and indexed into the new ones.
    """
    search = indexer.search
    with database.get_session() as session:
        started = PaperRepository(session).database_now()

    new_papers, new_chunks = search.papers.new_index_name(), search.chunks.new_index_name()
    created: list[str] = []
    papers = chunks = 0
    rejected: dict[str, str] = {}
    try:
        search.create_index(new_papers, search.papers)
        created.append(new_papers)
        search.create_index(new_chunks, search.chunks)
        created.append(new_chunks)
        after: str | None = None
        while True:
            with database.get_session() as session:
                page = PaperRepository(session).get_papers_page(after, batch_size)
            if not page:
                break
            result = indexer.write(page, paper_index=new_papers, chunk_index=new_chunks, delete_stale=False)
            if result.failed:  # a rebuild must be complete before it goes live
                raise RuntimeError(f"{len(result.failed)} papers failed to index, e.g. {next(iter(result.failed.items()))}")
            papers += len(result.indexed)
            chunks += result.chunks
            rejected.update(result.rejected)
            after = page[-1].arxiv_id
        for name, sent in ((new_papers, papers), (new_chunks, chunks)):
            search.refresh(name)
            in_index = search.count(name)
            if in_index != sent:  # verify what landed, not what was sent, before going live
                raise RuntimeError(f"{name} holds {in_index} documents but {sent} were copied")
    except Exception:
        for name in created:
            search.delete_index(name)
        raise

    replaced = search.point_alias_to(new_papers, search.papers) + search.point_alias_to(new_chunks, search.chunks)
    with database.get_session() as session:
        requeued = PaperRepository(session).requeue_changed_since(started)
    caught_up = index_pending_papers(database, indexer, batch_size).indexed
    if not keep_old:
        for name in replaced:
            search.delete_index(name)
    logger.info(
        "Rebuilt %s and %s with %d papers, %d chunks (%d rejected by the model); replaced %s",
        new_papers,
        new_chunks,
        papers,
        chunks,
        len(rejected),
        replaced,
    )
    return RebuildReport(
        indices=[new_papers, new_chunks],
        papers=papers,
        chunks=chunks,
        rejected=rejected,
        replaced=replaced,
        requeued=requeued,
        caught_up=caught_up,
    )
