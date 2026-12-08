"""Runs a search in the requested mode: BM25 over papers, vectors over chunks, or both fused with RRF."""

from src.schemas.search import MAX_FUSION_WINDOW, ChunkHit, MatchedChunk, SearchHit, SearchQuery, SearchResults
from src.services.embeddings import EmbeddingClient
from src.services.fusion import RRF_K, reciprocal_rank_fusion
from src.services.opensearch.client import OpenSearchClient
from src.services.prompt import Passage

SNIPPET_CHARS = 300


class SearchService:
    def __init__(self, opensearch: OpenSearchClient, embedder: EmbeddingClient, rrf_k: int = RRF_K):
        self._opensearch = opensearch
        self._embedder = embedder
        self._rrf_k = rrf_k  # the relevance check compares values; the app uses the default

    def search(self, query: SearchQuery) -> SearchResults:
        return self._search(query)[0]

    def passages(self, query: SearchQuery) -> tuple[list[Passage], list[SearchHit]]:
        """Full-text passages for the top papers (best chunk, or the abstract if none matched), with their hits."""
        results, chunks = self._search(query)
        passages = [
            Passage(hit.arxiv_id, hit.title, chunks[hit.arxiv_id].section, chunks[hit.arxiv_id].text)
            if hit.arxiv_id in chunks
            else Passage(hit.arxiv_id, hit.title, "Abstract", hit.abstract)  # found by keywords only
            for hit in results.hits
        ]
        return passages, results.hits

    def _search(self, query: SearchQuery) -> tuple[SearchResults, dict[str, ChunkHit]]:
        """The results, plus each vector-matched paper's full best chunk (results only carry a snippet)."""
        if query.mode == "bm25":
            return self._opensearch.search(query), {}  # never touches Ollama: keeps working when it is down

        # A fixed window, not offset + size: every page is then cut from the same ranking (no repeats or gaps).
        vector_hits = self._opensearch.vector_search(self._embedder.embed_query(query.q), query, papers=MAX_FUSION_WINDOW)
        chunks = {hit.arxiv_id: hit for hit in vector_hits}
        keyword: dict[str, SearchHit] = {}
        if query.mode == "vector":
            ranked = [(hit.arxiv_id, hit.score) for hit in vector_hits]
        else:
            # The same window for BM25 (model_copy skips validation, so size may exceed the API's limit of 50).
            bm25 = self._opensearch.search(query.model_copy(update={"offset": 0, "size": MAX_FUSION_WINDOW}))
            keyword = {hit.arxiv_id: hit for hit in bm25.hits}
            ranked = reciprocal_rank_fusion([list(keyword), list(chunks)], k=self._rrf_k)

        page = ranked[query.offset : query.offset + query.size]
        missing = [arxiv_id for arxiv_id, _ in page if arxiv_id not in keyword]
        papers = self._opensearch.get_papers(missing) if missing else {}
        hits = []
        for arxiv_id, score in page:
            hit = keyword.get(arxiv_id)
            if hit is None:
                if arxiv_id not in papers:
                    continue  # in the chunk index but not the papers index: the two are briefly out of step
                hit = SearchHit(**papers[arxiv_id], score=score)
            hits.append(hit.model_copy(update={"score": score, "matched_chunk": _matched(chunks.get(arxiv_id))}))
        return SearchResults(total=len(ranked), hits=hits, mode=query.mode), chunks


def _matched(chunk: ChunkHit | None) -> MatchedChunk | None:
    if chunk is None:
        return None
    text = chunk.text if len(chunk.text) <= SNIPPET_CHARS else chunk.text[:SNIPPET_CHARS].rsplit(" ", 1)[0] + "…"
    return MatchedChunk(section=chunk.section, snippet=text)
