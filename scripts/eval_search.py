"""
Relevance check for search: judged queries, precision@5 and MRR, for BM25 variants and the vector and hybrid modes.

    uv run python -m scripts.eval_search pool    # collect every variant's top 5 for each query (these get judged)
    uv run python -m scripts.eval_search judge   # mark each unjudged result relevant or not; saved after every answer
    uv run python -m scripts.eval_search score   # precision@5 and MRR per variant, and per query

Judgments live in eval/search_judgments.json and are only valid for the corpus named in that file.
"""

import argparse
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from opensearchpy import OpenSearch
from src.config import get_settings
from src.schemas.search import SearchMode, SearchQuery
from src.services.embeddings import EmbeddingClient
from src.services.fusion import RRF_K
from src.services.opensearch.client import OpenSearchClient
from src.services.opensearch.query import build_search_body
from src.services.search import SearchService

JUDGMENTS = Path("eval/search_judgments.json")
DEPTH = 5  # precision@5 and MRR@5; pooling goes exactly as deep as the metrics look

Body = dict[str, Any]


def _multi_match(body: Body) -> dict[str, Any]:
    return body["query"]["bool"]["must"][0]["multi_match"]


def _set(**changes: Any) -> Callable[[Body], None]:
    def apply(body: Body) -> None:
        _multi_match(body).update(changes)

    return apply


# Each variant changes the production query (build_search_body) in exactly one way, so a difference has one cause.
KEYWORD_VARIANTS: dict[str, Callable[[Body], None]] = {
    "baseline": lambda body: None,
    "equal_boosts": _set(fields=["title", "abstract", "authors"]),
    "title_heavy": _set(fields=["title^5", "abstract", "authors"]),
    "fuzzy": _set(fuzziness="AUTO", prefix_length=2),  # what the Week 3 reference does
    "all_terms": _set(operator="and"),  # every word must match, instead of any
}

# Stage 4 modes, through the real SearchService (fusion, windowing and collapse included): (mode, RRF constant).
MODE_VARIANTS: dict[str, tuple[SearchMode, int]] = {
    "vector": ("vector", RRF_K),
    "hybrid": ("hybrid", RRF_K),
    "hybrid_k20": ("hybrid", 20),  # more weight on each list's top ranks
}
VARIANTS = [*KEYWORD_VARIANTS, *MODE_VARIANTS]


@dataclass
class Clients:
    raw: OpenSearch  # keyword variants edit the request body directly
    alias: str
    opensearch: OpenSearchClient  # mode variants go through the real SearchService
    embedder: EmbeddingClient


def load() -> dict[str, Any]:
    return json.loads(JUDGMENTS.read_text())


def save(data: dict[str, Any]) -> None:
    JUDGMENTS.write_text(json.dumps(data, indent=2) + "\n")


def top_ids(clients: Clients, q: str, variant: str) -> list[str]:
    if variant in MODE_VARIANTS:
        mode, rrf_k = MODE_VARIANTS[variant]
        results = SearchService(clients.opensearch, clients.embedder, rrf_k=rrf_k).search(SearchQuery(q=q, mode=mode, size=DEPTH))
        return [hit.arxiv_id for hit in results.hits]
    body = build_search_body(SearchQuery(q=q, size=DEPTH))
    KEYWORD_VARIANTS[variant](body)
    body["_source"] = False
    body.pop("highlight")
    return [hit["_id"] for hit in clients.raw.search(index=clients.alias, body=body)["hits"]["hits"]]  # _id is the arxiv_id


def pool(clients: Clients) -> None:
    """Judge the union of every variant's top results, so each variant is scored on judged documents only."""
    data = load()
    added = 0
    for query in data["queries"]:
        for variant in VARIANTS:
            for arxiv_id in top_ids(clients, query["q"], variant):
                if arxiv_id not in query["judgments"]:
                    query["judgments"][arxiv_id] = None
                    added += 1
    save(data)
    unjudged = sum(mark is None for query in data["queries"] for mark in query["judgments"].values())
    print(f"Added {added} results to the pool; {unjudged} still to judge.")


def judge(clients: Clients) -> None:
    data = load()
    for query in data["queries"]:
        todo = [arxiv_id for arxiv_id, mark in query["judgments"].items() if mark is None]
        for n, arxiv_id in enumerate(todo, 1):
            doc = clients.raw.get(index=clients.alias, id=arxiv_id)["_source"]
            print(f"\n=== {query['q']!r} ({n}/{len(todo)})\nNeed: {query['need']}\n\n{doc['title']}\n\n{doc['abstract'][:700]}")
            answer = ""
            while answer not in {"y", "n", "s", "q"}:
                answer = input("\nRelevant? [y]es / [n]o / [s]kip / [q]uit: ").strip().lower()
            if answer == "q":
                return
            if answer in {"y", "n"}:
                query["judgments"][arxiv_id] = answer == "y"
                save(data)  # saved after every answer, so quitting loses nothing
    print("Everything is judged.")


def score(clients: Clients) -> None:
    data = load()
    queries = [query["q"] for query in data["queries"]]
    precision: dict[str, list[float]] = {}
    unjudged: dict[str, int] = {}
    reciprocal_ranks: dict[str, list[float]] = {}
    for variant in VARIANTS:
        precision[variant], reciprocal_ranks[variant], unjudged[variant] = [], [], 0
        for query in data["queries"]:
            marks = [query["judgments"].get(arxiv_id) for arxiv_id in top_ids(clients, query["q"], variant)]
            unjudged[variant] += sum(mark is None for mark in marks)
            relevant = [mark is True for mark in marks]  # fewer than 5 hits counts as misses, as usual for P@k
            precision[variant].append(sum(relevant) / DEPTH)
            reciprocal_ranks[variant].append(next((1 / rank for rank, rel in enumerate(relevant, 1) if rel), 0.0))

    print(f"\n{'variant':<14}{'P@5':>7}{'MRR':>7}{'unjudged':>10}")
    for variant in VARIANTS:
        p, mrr = sum(precision[variant]) / len(queries), sum(reciprocal_ranks[variant]) / len(queries)
        print(f"{variant:<14}{p:>7.3f}{mrr:>7.3f}{unjudged[variant]:>10}")
    if any(unjudged.values()):
        print("\nUnjudged results count as not relevant: run `pool` and `judge` first for a fair comparison.")

    print(f"\nP@5 per query\n{'query':<36}" + "".join(f"{v[:12]:>13}" for v in VARIANTS))
    for i, q in enumerate(queries):
        print(f"{q[:35]:<36}" + "".join(f"{precision[v][i]:>13.1f}" for v in VARIANTS))


def main() -> None:
    parser = argparse.ArgumentParser(description="Relevance check for search.")
    parser.add_argument("command", choices=["pool", "judge", "score"])
    args = parser.parse_args()

    settings = get_settings()
    raw = OpenSearch(hosts=[settings.opensearch.host], timeout=settings.opensearch.timeout_seconds)
    opensearch = OpenSearchClient(settings)
    embedder = EmbeddingClient(settings.ollama_host, settings.embedding)
    try:
        clients = Clients(raw=raw, alias=settings.opensearch.index_alias, opensearch=opensearch, embedder=embedder)
        {"pool": pool, "judge": judge, "score": score}[args.command](clients)
    finally:
        embedder.close()
        opensearch.close()
        raw.close()


if __name__ == "__main__":
    main()
