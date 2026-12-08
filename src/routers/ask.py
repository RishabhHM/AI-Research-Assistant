import logging

from fastapi import APIRouter, HTTPException
from opensearchpy.exceptions import ConnectionError as OpenSearchConnectionError
from opensearchpy.exceptions import NotFoundError
from src.dependencies import AskServiceDep
from src.schemas.ask import AskRequest, AskResponse
from src.services.answering import PromptCutError
from src.services.ollama.client import LLMError, LLMTimeout, LLMUnavailable

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Ask"])


@router.post("/ask", response_model=AskResponse)
async def ask(request: AskRequest, asker: AskServiceDep) -> AskResponse:
    """
    Answer a question from the papers, citing them.

    The top papers from hybrid search (one passage each) go to a local LLM, which answers only from them and cites
    them as [1], [2]...; `sources` lists only the papers it cites. `refused` means the papers don't cover the
    question; `uncited` means the answer has no valid citation, so it can't be checked against the papers.
    If the embedding model is down, passages come from keyword search (`search_mode: bm25`).
    """
    try:
        return await asker.ask(request)
    except LLMUnavailable as e:
        logger.warning("LLM unavailable: %s", e)
        raise HTTPException(status_code=503, detail="The language model is unavailable")
    except LLMTimeout as e:
        logger.warning("LLM timed out: %s", e)
        raise HTTPException(status_code=504, detail=str(e))
    except LLMError as e:  # Ollama itself refused (e.g. the model isn't pulled): the failure is upstream
        logger.error("LLM error: %s", e)
        raise HTTPException(status_code=502, detail=str(e))
    except NotFoundError:
        raise HTTPException(status_code=503, detail="Search index not built yet: run the arxiv_ingestion DAG or scripts.reindex")
    except OpenSearchConnectionError as e:
        logger.warning("Search unavailable: %s", e)
        raise HTTPException(status_code=503, detail="Search is temporarily unavailable")
    except PromptCutError as e:  # our bug: the prompt budget let passages be dropped
        logger.error("Prompt was cut: %s", e)
        raise HTTPException(status_code=500, detail="The question could not be answered reliably (prompt too long)")
