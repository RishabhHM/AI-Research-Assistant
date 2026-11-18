import logging
from typing import Annotated

from fastapi import APIRouter, HTTPException, Query
from opensearchpy.exceptions import ConnectionError as OpenSearchConnectionError
from opensearchpy.exceptions import NotFoundError
from src.dependencies import OpenSearchDep
from src.schemas.search import SearchQuery, SearchResults

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Search"])


@router.get("/search", response_model=SearchResults)
def search(query: Annotated[SearchQuery, Query()], opensearch: OpenSearchDep) -> SearchResults:
    """
    Keyword (BM25) search over paper titles, abstracts and authors.

    Repeat `categories` to filter by several (`?categories=cs.AI&categories=cs.LG`).
    `sort=date` returns the newest matching papers first.
    """
    try:
        return opensearch.search(query)
    except NotFoundError:
        # The alias doesn't exist yet: a fresh setup before the first indexing run.
        raise HTTPException(status_code=503, detail="Search index not built yet: run the arxiv_ingestion DAG or scripts.reindex")
    except OpenSearchConnectionError as e:  # also covers timeouts
        logger.warning("Search unavailable: %s", e)
        raise HTTPException(status_code=503, detail="Search is temporarily unavailable")
