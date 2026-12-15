import json
import logging
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from opensearchpy.exceptions import ConnectionError as OpenSearchConnectionError
from opensearchpy.exceptions import NotFoundError
from src.dependencies import AskServiceDep
from src.schemas.ask import AskRequest, AskResponse
from src.services.answering import Prepared, PromptCutError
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
    except (NotFoundError, OpenSearchConnectionError) as e:
        raise _search_error(e)
    except (LLMError, PromptCutError) as e:
        status, detail = llm_error_response(e)
        raise HTTPException(status_code=status, detail=detail)


@router.post("/ask/stream")
async def ask_stream(request: AskRequest, asker: AskServiceDep) -> StreamingResponse:
    """
    The same answer as `/ask`, as server-sent events while the model writes:

    - `passages`: the numbered passages the model sees (what `[2]` refers to), sent right after retrieval;
    - `token`: `{"text": ...}`, repeatedly;
    - `done`: exactly the `/ask` response (cleaned text, cited sources, flags, timings);
    - `error`: `{"status", "detail"}` if the model fails after the stream started (the HTTP status is already 200).

    Search failures happen before the stream starts, so they are ordinary 503s. Read it with `fetch` (EventSource is GET-only).
    """
    try:
        prepared = await asker.prepare(request)  # search failures are still proper HTTP errors here
    except (NotFoundError, OpenSearchConnectionError) as e:
        raise _search_error(e)

    async def events() -> AsyncIterator[str]:
        yield _sse("passages", _passages_event(prepared))
        try:
            async for item in asker.stream(prepared):
                if isinstance(item, str):
                    yield _sse("token", {"text": item})
                else:
                    yield _sse("done", item.model_dump(mode="json"))
        except (LLMError, PromptCutError) as e:  # the status line is already sent: report it in the stream
            status, detail = llm_error_response(e)
            yield _sse("error", {"status": status, "detail": detail})

    # A client that disconnects cancels this response; closing the generator closes Ollama's stream, which stops it.
    return StreamingResponse(
        events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    )


def llm_error_response(e: Exception) -> tuple[int, str]:
    """The status and message for a failure while answering: shared by /ask and the stream so they can't drift apart."""
    if isinstance(e, LLMUnavailable):
        logger.warning("LLM unavailable: %s", e)
        return 503, "The language model is unavailable"
    if isinstance(e, LLMTimeout):
        logger.warning("LLM timed out: %s", e)
        return 504, str(e)
    if isinstance(e, PromptCutError):  # our bug: the prompt budget let passages be dropped
        logger.error("Prompt was cut: %s", e)
        return 500, "The question could not be answered reliably (prompt too long)"
    logger.error("LLM error: %s", e)  # Ollama itself refused (e.g. the model isn't pulled): the failure is upstream
    return 502, str(e)


def _search_error(e: Exception) -> HTTPException:
    if isinstance(e, NotFoundError):
        return HTTPException(status_code=503, detail="Search index not built yet: run the arxiv_ingestion DAG or scripts.reindex")
    logger.warning("Search unavailable: %s", e)
    return HTTPException(status_code=503, detail="Search is temporarily unavailable")


def _passages_event(prepared: Prepared) -> dict[str, Any]:
    by_id = {hit.arxiv_id: hit for hit in prepared.hits}
    passages = prepared.prompt.passages if prepared.prompt else []
    return {
        "search_mode": prepared.query.mode,
        "passages": [
            {"number": n, "arxiv_id": p.arxiv_id, "title": p.title, "section": p.section, "pdf_url": by_id[p.arxiv_id].pdf_url}
            for n, p in enumerate(passages, 1)
        ],
    }


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"
