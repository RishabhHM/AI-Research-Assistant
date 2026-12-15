"""Answers a question from the papers: retrieve passages, prompt the LLM, keep only what it cites."""

import logging
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass

import anyio
from src.config import Settings
from src.schemas.ask import AskRequest, AskResponse, AskTimings, PaperSource
from src.schemas.search import SearchHit, SearchQuery
from src.services.embeddings import EmbeddingError
from src.services.ollama.client import Generation, OllamaClient
from src.services.prompt import REFUSAL, Passage, Prompt, build_prompt, parse_answer
from src.services.search import SearchService

logger = logging.getLogger(__name__)

PREVIEW_CHARS = 300


class PromptCutError(Exception):
    """The model read about num_ctx tokens: passages were dropped, so the answer can't be trusted."""


@dataclass(frozen=True)
class Prepared:
    """Everything decided before the model writes: shared by /ask and /ask/stream."""

    query: SearchQuery  # its mode may have fallen back to bm25
    hits: list[SearchHit]
    prompt: Prompt | None  # None: nothing was retrieved, so the answer is the refusal
    start: float
    retrieval_s: float


class AskService:
    def __init__(self, search: SearchService, llm: OllamaClient, settings: Settings):
        self._search = search
        self._llm = llm
        self._model = settings.generation.model
        self._passages = settings.ask.passages
        self._budget = settings.generation.num_ctx - settings.generation.num_predict - settings.ask.prompt_margin_tokens

    async def prepare(self, request: AskRequest) -> Prepared:
        """Retrieve passages (falling back to bm25 if the embedding model is down) and build the prompt."""
        start = time.perf_counter()
        query = SearchQuery(q=request.question, categories=request.categories, size=self._passages)
        try:
            # The search clients are sync: run them in a worker thread so the event loop never blocks.
            passages, hits = await anyio.to_thread.run_sync(self._search.passages, query)
        except EmbeddingError as e:  # the embedding model is down: keywords only, and say so
            logger.warning("Embedding unavailable, answering from bm25: %s", e)
            query = query.model_copy(update={"mode": "bm25"})
            passages, hits = await anyio.to_thread.run_sync(self._search.passages, query)
        prompt = build_prompt(request.question, passages, self._budget) if passages else None
        return Prepared(query=query, hits=hits, prompt=prompt, start=start, retrieval_s=time.perf_counter() - start)

    async def ask(self, request: AskRequest) -> AskResponse:
        prepared = await self.prepare(request)
        if prepared.prompt is None:  # nothing matched at all: no point asking the model
            return self._refusal(prepared)
        generation = await self._llm.generate(prepared.prompt.user, system=prepared.prompt.system)
        return self._finish(prepared, generation)

    async def stream(self, prepared: Prepared) -> AsyncIterator[str | AskResponse]:
        """Text pieces as the model writes them, then the same AskResponse /ask returns."""
        if prepared.prompt is None:
            yield self._refusal(prepared)
            return
        async for event in self._llm.generate_stream(prepared.prompt.user, system=prepared.prompt.system):
            if isinstance(event, Generation):
                yield self._finish(prepared, event)
            else:
                yield event

    def _finish(self, prepared: Prepared, generation: Generation) -> AskResponse:
        prompt = prepared.prompt
        assert prompt is not None  # _finish only runs after the model was asked
        if generation.prompt_cut:  # the budget failed: an answer missing passages is worse than none
            raise PromptCutError(f"Ollama read {generation.prompt_tokens} tokens of a {prompt.estimated_tokens}-token estimate")
        answer = parse_answer(generation.text, prompt.passages)
        by_id = {hit.arxiv_id: hit for hit in prepared.hits}
        sources = [_source(c.number, c.passage, by_id[c.passage.arxiv_id]) for c in answer.citations]
        return self._response(
            prepared,
            answer.text,
            sources,
            refused=answer.refused,
            uncited=not answer.refused and not sources,
            generation_s=generation.seconds,
        )

    def _refusal(self, prepared: Prepared) -> AskResponse:
        return self._response(prepared, REFUSAL, [], refused=True, uncited=False, generation_s=0.0)

    def _response(
        self,
        prepared: Prepared,
        text: str,
        sources: list[PaperSource],
        *,
        refused: bool,
        uncited: bool,
        generation_s: float,
    ) -> AskResponse:
        return AskResponse(
            answer=text,
            sources=sources,
            refused=refused,
            uncited=uncited,
            search_mode=prepared.query.mode,
            model=self._model,
            passages_used=len(prepared.prompt.passages) if prepared.prompt else 0,
            timings=AskTimings(
                retrieval_s=round(prepared.retrieval_s, 2),
                generation_s=round(generation_s, 2),
                total_s=round(time.perf_counter() - prepared.start, 2),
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
