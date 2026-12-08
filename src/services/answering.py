"""Answers a question from the papers: retrieve passages, prompt the LLM, keep only what it cites."""

import logging
import time

import anyio
from src.config import Settings
from src.schemas.ask import AskRequest, AskResponse, AskTimings, PaperSource
from src.schemas.search import SearchHit, SearchQuery
from src.services.embeddings import EmbeddingError
from src.services.ollama.client import OllamaClient
from src.services.prompt import REFUSAL, Passage, build_prompt, parse_answer
from src.services.search import SearchService

logger = logging.getLogger(__name__)

PREVIEW_CHARS = 300


class PromptCutError(Exception):
    """The model read about num_ctx tokens: passages were dropped, so the answer can't be trusted."""


class AskService:
    def __init__(self, search: SearchService, llm: OllamaClient, settings: Settings):
        self._search = search
        self._llm = llm
        self._model = settings.generation.model
        self._passages = settings.ask.passages
        self._budget = settings.generation.num_ctx - settings.generation.num_predict - settings.ask.prompt_margin_tokens

    async def ask(self, request: AskRequest) -> AskResponse:
        start = time.perf_counter()
        query = SearchQuery(q=request.question, categories=request.categories, size=self._passages)
        try:
            # The search clients are sync: run them in a worker thread so the event loop never blocks.
            passages, hits = await anyio.to_thread.run_sync(self._search.passages, query)
        except EmbeddingError as e:  # the embedding model is down: keywords only, and say so
            logger.warning("Embedding unavailable, answering from bm25: %s", e)
            query = query.model_copy(update={"mode": "bm25"})
            passages, hits = await anyio.to_thread.run_sync(self._search.passages, query)
        retrieval_s = time.perf_counter() - start

        if not passages:  # nothing matched at all: no point asking the model
            return self._response(
                REFUSAL, [], refused=True, uncited=False, query=query, used=0, timings=(start, retrieval_s, 0.0)
            )

        prompt = build_prompt(request.question, passages, self._budget)
        generation = await self._llm.generate(prompt.user, system=prompt.system)
        if generation.prompt_cut:  # the budget failed: an answer missing passages is worse than none
            raise PromptCutError(f"Ollama read {generation.prompt_tokens} tokens of a {prompt.estimated_tokens}-token estimate")
        answer = parse_answer(generation.text, prompt.passages)
        by_id = {hit.arxiv_id: hit for hit in hits}
        sources = [_source(c.number, c.passage, by_id[c.passage.arxiv_id]) for c in answer.citations]
        return self._response(
            answer.text,
            sources,
            refused=answer.refused,
            uncited=not answer.refused and not sources,
            query=query,
            used=len(prompt.passages),
            timings=(start, retrieval_s, generation.seconds),
        )

    def _response(
        self,
        text: str,
        sources: list[PaperSource],
        *,
        refused: bool,
        uncited: bool,
        query: SearchQuery,
        used: int,
        timings: tuple[float, float, float],
    ) -> AskResponse:
        start, retrieval_s, generation_s = timings
        return AskResponse(
            answer=text,
            sources=sources,
            refused=refused,
            uncited=uncited,
            search_mode=query.mode,
            model=self._model,
            passages_used=used,
            timings=AskTimings(
                retrieval_s=round(retrieval_s, 2),
                generation_s=round(generation_s, 2),
                total_s=round(time.perf_counter() - start, 2),
            ),
        )


def _source(number: int, passage: Passage, hit: SearchHit) -> PaperSource:
    preview = hit.abstract if len(hit.abstract) <= PREVIEW_CHARS else hit.abstract[:PREVIEW_CHARS].rsplit(" ", 1)[0] + "…"
    return PaperSource(
        arxiv_id=hit.arxiv_id,
        title=hit.title,
        authors=hit.authors,
        pdf_url=hit.pdf_url,
        abstract_preview=preview,
        citation=number,
        section=passage.section,
    )
