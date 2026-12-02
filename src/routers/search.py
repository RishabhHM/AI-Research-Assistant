import logging
from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, Request
from opensearchpy.exceptions import ConnectionError as OpenSearchConnectionError
from opensearchpy.exceptions import NotFoundError
from src.dependencies import SearchServiceDep
from src.schemas.search import SearchQuery, SearchResults
from src.services.embeddings import EmbeddingError

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Search"])


@router.get("/search", response_model=SearchResults)
def search(query: Annotated[SearchQuery, Query()], searcher: SearchServiceDep, request: Request) -> SearchResults:
    """
    Search papers in one of three modes:

    - `hybrid` (default): keywords and meaning, fused with reciprocal rank fusion: papers both searches find rank first.
    - `bm25`: keywords in titles, abstracts and authors, with highlights. The default when `sort=date`.
    - `vector`: by meaning, over abstracts and parsed sections.

    Vector and hybrid hits show their best-matching chunk and page through the top 100.
    Repeat `categories` to filter by several (`?categories=cs.AI&categories=cs.LG`).
    `sort=date` (newest matching papers first) needs `mode=bm25`.
    If the embedding model is down, a search without `mode` falls back to bm25 (the response says `mode: bm25`);
    an explicit `mode=vector` or `mode=hybrid` is a 503.
    """
    try:
        try:
            return searcher.search(query)
        except EmbeddingError as e:  # vector and hybrid only: bm25 never embeds
            if "mode" in request.query_params:  # the caller chose this mode: say plainly that it is unavailable
                logger.warning("Embedding unavailable for mode=%s: %s", query.mode, e)
                raise HTTPException(
                    status_code=503,
                    detail=f"mode={query.mode} needs the embedding model, which is unavailable; mode=bm25 still works",
                )
            # The default, not the caller's choice: degrade to bm25, visibly (the response says mode=bm25).
            logger.warning("Embedding unavailable; the default search fell back to bm25: %s", e)
            return searcher.search(query.model_copy(update={"mode": "bm25"}))
    except NotFoundError:
        # The alias doesn't exist yet: a fresh setup before the first indexing run.
        raise HTTPException(status_code=503, detail="Search index not built yet: run the arxiv_ingestion DAG or scripts.reindex")
    except OpenSearchConnectionError as e:  # also covers timeouts
        logger.warning("Search unavailable: %s", e)
        raise HTTPException(status_code=503, detail="Search is temporarily unavailable")
