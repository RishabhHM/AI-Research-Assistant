"""Turns a validated SearchQuery into an OpenSearch request body. Pure: no I/O, so it is tested without OpenSearch."""

from typing import Any

from src.schemas.search import MAX_RESULT_WINDOW, ChunkHit, SearchHit, SearchQuery, SearchResults

# Where the words are searched, and how much each field counts. Starting guesses; Step 11 measures them.
SEARCH_FIELDS = ["title^3", "abstract^2", "authors"]
RESULT_FIELDS = ["arxiv_id", "title", "authors", "abstract", "categories", "published_date", "pdf_url"]
VECTOR_RESULT_FIELDS = ["arxiv_id", "chunk_index", "section", "text"]  # never the 768-number vector
CANDIDATE_CHUNKS_PER_PAPER = 10  # chunks considered per paper wanted: one paper can own many of the nearest chunks


def build_search_body(query: SearchQuery) -> dict[str, Any]:
    body: dict[str, Any] = {
        "query": {"bool": {"must": [_text_match(query.q)], "filter": _filters(query)}},
        "from": query.offset,
        "size": query.size,
        "track_total_hits": True,  # exact totals (otherwise capped at 10,000)
        "_source": RESULT_FIELDS,
        "highlight": {
            "pre_tags": ["<mark>"],
            "post_tags": ["</mark>"],
            "fields": {
                "title": {"number_of_fragments": 0},  # the whole title, with matches marked
                "abstract": {"fragment_size": 150, "number_of_fragments": 2},
            },
        },
    }
    if query.sort == "date":
        body["sort"] = [{"published_date": "desc"}, "_score"]  # newest first; the text still has to match
    return body


def _text_match(text: str) -> dict[str, Any]:
    return {
        "multi_match": {
            "query": text,
            "fields": SEARCH_FIELDS,
            "type": "best_fields",  # score by the best-matching field...
            "tie_breaker": 0.3,  # ...plus 30% of the others, so matching in title AND abstract ranks higher
        }
    }


def _filters(query: SearchQuery) -> list[dict[str, Any]]:
    """Narrow which papers count without changing their scores (filter context is also cached)."""
    filters: list[dict[str, Any]] = []
    if query.categories:
        filters.append({"terms": {"categories": query.categories}})
    if query.published_from or query.published_to:
        bounds: dict[str, str] = {}
        if query.published_from:
            bounds["gte"] = query.published_from.isoformat()
        if query.published_to:
            bounds["lte"] = query.published_to.isoformat()  # OpenSearch rounds a date-only upper bound to the end of that day
        filters.append({"range": {"published_date": bounds}})
    return filters


def parse_search_response(response: dict[str, Any]) -> SearchResults:
    """Turn OpenSearch's response into typed results."""
    hits = []
    for raw in response["hits"]["hits"]:
        highlight = raw.get("highlight", {})  # a field is missing when it didn't match (e.g. an authors-only match)
        hits.append(
            SearchHit(
                **raw["_source"],
                score=raw["_score"],  # present even when sorting by date, because _score is the tie-breaker
                title_highlight=next(iter(highlight.get("title", [])), None),
                abstract_highlights=highlight.get("abstract", []),
            )
        )
    return SearchResults(total=response["hits"]["total"]["value"], hits=hits)


def build_vector_body(vector: list[float], query: SearchQuery, papers: int) -> dict[str, Any]:
    """The chunks nearest the query vector, one per paper (its best), with the filters applied inside the vector search."""
    knn: dict[str, Any] = {"vector": vector, "k": min(papers * CANDIDATE_CHUNKS_PER_PAPER, MAX_RESULT_WINDOW)}
    if filters := _filters(query):
        knn["filter"] = {"bool": {"filter": filters}}  # lucene filters during the graph search: still k results
    return {
        "size": papers,
        "query": {"knn": {"embedding": knn}},
        "collapse": {"field": "arxiv_id"},  # without it, one parsed paper's chunks fill the page
        "_source": VECTOR_RESULT_FIELDS,
    }


def parse_vector_response(response: dict[str, Any]) -> list[ChunkHit]:
    return [ChunkHit(**raw["_source"], score=raw["_score"]) for raw in response["hits"]["hits"]]
