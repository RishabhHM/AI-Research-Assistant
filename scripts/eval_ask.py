"""
Answer-quality check for /ask: the questions in eval/ask_questions.json, answered by the real AskService, judged per sentence.

    uv run python -m scripts.eval_ask run --passages 5    # answer every question; saves eval/ask_runs/passages5.json
    uv run python -m scripts.eval_ask score               # behaviour, citation support and coverage, time, per variant

Runs keep the passages the model saw, so judgments (eval/ask_judgments.json) can be checked without re-running the model.
"""

import argparse
import asyncio
import json
import re
import statistics
from pathlib import Path
from typing import Any

from src.config import AskSettings, get_settings
from src.schemas.ask import AskRequest
from src.services.answering import AskService
from src.services.embeddings import EmbeddingClient
from src.services.ollama.client import OllamaClient
from src.services.opensearch.client import OpenSearchClient
from src.services.search import SearchService

QUESTIONS = Path("eval/ask_questions.json")
RUNS = Path("eval/ask_runs")
JUDGMENTS = Path("eval/ask_judgments.json")
CITATION = re.compile(r"\[(\d+)\]")


def sentences(answer: str) -> list[str]:
    """The units that get judged: sentences and list items (an answer's lines split at sentence ends)."""
    # "claim. [1] Next" cites the claim before it, as a reader takes it: move such citations before the full stop.
    # Only when a new sentence (capital letter) or the end follows: "[3] proposes X" is a citation used as a subject.
    answer = re.sub(r"([.!?])\s*((?:\[\d+\])+)(?=\s+[A-Z]|\s*$)", r" \2\1", answer)
    parts = re.split(r"(?<=[.!?])\s+|\n+", answer)
    return [part.strip() for part in parts if part.strip()]


async def run(passages: int) -> None:
    settings = get_settings()
    settings = settings.model_copy(update={"ask": AskSettings(passages=passages)})
    opensearch, embedder, llm = (
        OpenSearchClient(settings),
        EmbeddingClient(settings.ollama_host, settings.embedding),
        OllamaClient(settings),
    )
    service = AskService(SearchService(opensearch, embedder), llm, settings)
    results = []
    try:
        for item in json.loads(QUESTIONS.read_text())["questions"]:
            request = AskRequest(question=item["q"])
            prepared = await service.prepare(request)  # retrieval is deterministic: the same passages ask() will use
            response = await service.ask(request)
            seen = prepared.prompt.passages if prepared.prompt else []
            results.append(
                {
                    "q": item["q"],
                    "group": item["group"],
                    "passages": [{"number": n, **vars(p)} for n, p in enumerate(seen, 1)],
                    "response": response.model_dump(mode="json"),
                }
            )
            print(
                f"{response.timings.total_s:>5}s  refused={response.refused!s:5} uncited={response.uncited!s:5}  {item['q'][:60]}"
            )
    finally:
        await llm.close()
        embedder.close()
        opensearch.close()
    RUNS.mkdir(exist_ok=True)
    out = RUNS / f"passages{passages}.json"
    out.write_text(
        json.dumps({"variant": f"passages{passages}", "model": settings.generation.model, "answers": results}, indent=2) + "\n"
    )
    print(f"Saved {out}")


def score() -> None:
    questions = {item["q"]: item for item in json.loads(QUESTIONS.read_text())["questions"]}
    judgments: dict[str, Any] = json.loads(JUDGMENTS.read_text())["answers"] if JUDGMENTS.exists() else {}
    for path in sorted(RUNS.glob("passages*.json")):
        run_data = json.loads(path.read_text())
        variant = run_data["variant"]
        answered = no_sources = right_paper = cited = supported = factual = factual_cited = unjudged = 0
        answerable_total = unanswerable_total = 0
        times = []
        for answer in run_data["answers"]:
            response, item = answer["response"], questions[answer["q"]]
            times.append(response["timings"]["total_s"])
            judged = judgments.get(f"{variant}|{answer['q']}")
            seen = {passage["arxiv_id"] for passage in answer["passages"]}
            answerable = bool(set(item.get("should_cite", [])) & seen)  # a passage this variant saw answers it
            if answerable:
                answerable_total += 1
                answered += not response["refused"]
                cited_ids = {source["arxiv_id"] for source in response["sources"]}
                right_paper += bool(cited_ids & set(item["should_cite"]))
            else:  # off-topic, uncovered, or on-topic with nothing answerable retrieved: no sources is right
                unanswerable_total += 1
                no_sources += not response["sources"]
            if judged is None:
                unjudged += not response["refused"]  # a refusal has no sentences to judge
                continue
            for label in judged["sentences"]:
                has_citation = bool(CITATION.search(label["text"]))
                if has_citation:
                    cited += 1
                    supported += label["supported"] is True
                if label["factual"]:
                    factual += 1
                    factual_cited += has_citation
        print(f"\n=== {variant} ({run_data['model']})")
        print(f"Answerable, answered:       {answered}/{answerable_total}")
        print(f"Unanswerable, no sources:   {no_sources}/{unanswerable_total}")
        print(f"Right paper cited:          {right_paper}/{answerable_total}")
        print(f"Citation support:           {supported}/{cited} = {supported / max(cited, 1):.0%}")
        print(f"Citation coverage:          {factual_cited}/{factual} = {factual_cited / max(factual, 1):.0%}")
        print(f"Time (s):                   median {statistics.median(times):.1f}, max {max(times):.1f}")
        if unjudged:
            print(f"Unjudged answers:           {unjudged} (support and coverage leave them out)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Answer-quality check for /ask.")
    sub = parser.add_subparsers(dest="command", required=True)
    run_parser = sub.add_parser("run")
    run_parser.add_argument("--passages", type=int, default=5)
    sub.add_parser("score")
    args = parser.parse_args()
    if args.command == "run":
        asyncio.run(run(args.passages))
    else:
        score()


if __name__ == "__main__":
    main()
