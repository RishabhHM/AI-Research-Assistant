import logging
from typing import Annotated

from fastapi import APIRouter, HTTPException, Query
from opensearchpy.exceptions import ConnectionError as OpenSearchConnectionError
from opensearchpy.exceptions import NotFoundError
from src.dependencies import SearchServiceDep
from src.schemas.search import SearchQuery, SearchResults
from src.services.embeddings import EmbeddingError

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Search"])


@router.get("/search", response_model=SearchResults)
def search(query: Annotated[SearchQuery, Query()], searcher: SearchServiceDep) -> SearchResults:
    """
    Search papers in one of three modes:

    - `bm25` (default): keywords in titles, abstracts and authors, with highlights.
    - `vector`: by meaning, over abstracts and parsed sections; each hit shows its best-matching chunk.
    - `hybrid`: both, fused with reciprocal rank fusion: papers both searches find rank first.

    Repeat `categories` to filter by several (`?categories=cs.AI&categories=cs.LG`).
    `sort=date` (newest matching papers first) needs `mode=bm25`. Vector and hybrid page through the top 100.
    """
    try:
        return searcher.search(query)
    except NotFoundError:
        # The alias doesn't exist yet: a fresh setup before the first indexing run.
        raise HTTPException(status_code=503, detail="Search index not built yet: run the arxiv_ingestion DAG or scripts.reindex")
    except OpenSearchConnectionError as e:  # also covers timeouts
        logger.warning("Search unavailable: %s", e)
        raise HTTPException(status_code=503, detail="Search is temporarily unavailable")
    except EmbeddingError as e:  # vector and hybrid only: bm25 never embeds
        logger.warning("Embedding unavailable for mode=%s: %s", query.mode, e)
        raise HTTPException(
            status_code=503, detail=f"mode={query.mode} needs the embedding model, which is unavailable; mode=bm25 still works"
        )
