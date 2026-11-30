from datetime import UTC, date, datetime

import pytest
from pydantic import ValidationError
from src.schemas.search import SearchQuery
from src.services.opensearch.query import build_search_body, build_vector_body, parse_search_response, parse_vector_response


def test_relevance_search_matches_text_in_weighted_fields_and_sorts_by_score():
    body = build_search_body(SearchQuery(q="graph neural networks"))

    match = body["query"]["bool"]["must"][0]["multi_match"]
    assert match["query"] == "graph neural networks"
    assert match["fields"] == ["title^3", "abstract^2", "authors"]
    assert "fuzziness" not in match  # BERT must not match BART
    assert "sort" not in body  # no sort = by score
    assert body["query"]["bool"]["filter"] == []


def test_filters_narrow_results_without_affecting_the_score():
    body = build_search_body(
        SearchQuery(q="agents", categories=["cs.AI", "cs.LG"], published_from=date(2026, 9, 1), published_to=date(2026, 9, 4))
    )

    assert body["query"]["bool"]["filter"] == [
        {"terms": {"categories": ["cs.AI", "cs.LG"]}},
        {"range": {"published_date": {"gte": "2026-09-01", "lte": "2026-09-04"}}},
    ]
    assert len(body["query"]["bool"]["must"]) == 1  # only the text match is scored


def test_date_sort_keeps_the_text_match_and_breaks_ties_by_score():
    body = build_search_body(SearchQuery(q="agents", sort="date"))

    assert body["sort"] == [{"published_date": "desc"}, "_score"]
    assert body["query"]["bool"]["must"]


def test_paging_maps_to_from_and_size():
    body = build_search_body(SearchQuery(q="agents", size=20, offset=40))
    assert (body["from"], body["size"]) == (40, 20)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"q": "   "},  # blank after stripping
        {"q": "agents", "size": 0},
        {"q": "agents", "size": 51},
        {"q": "agents", "offset": 9_995, "size": 10},  # beyond max_result_window
        {"q": "agents", "published_from": date(2026, 9, 5), "published_to": date(2026, 9, 1)},
    ],
)
def test_invalid_requests_are_rejected(kwargs):
    with pytest.raises(ValidationError):
        SearchQuery(**kwargs)


def _raw_hit(arxiv_id: str, highlight: dict | None = None) -> dict:
    """The shape OpenSearch really returns (trimmed)."""
    hit = {
        "_id": arxiv_id,
        "_score": 12.5,
        "_source": {
            "arxiv_id": arxiv_id,
            "title": "Graph Neural Networks",
            "authors": ["Ada Lovelace"],
            "abstract": "We study graphs.",
            "categories": ["cs.LG"],
            "published_date": "2026-09-04T23:53:21+00:00",
            "pdf_url": f"https://arxiv.org/pdf/{arxiv_id}v1",
        },
    }
    if highlight is not None:
        hit["highlight"] = highlight
    return hit


def test_parse_search_response_maps_hits_scores_and_highlights():
    response = {
        "hits": {
            "total": {"value": 2, "relation": "eq"},
            "hits": [
                _raw_hit(
                    "2609.00001", {"title": ["<mark>Graph</mark> Neural Networks"], "abstract": ["We study <mark>graphs</mark>."]}
                ),
                _raw_hit("2609.00002"),  # matched only on authors: no highlight at all
            ],
        }
    }

    results = parse_search_response(response)

    assert results.total == 2
    first, second = results.hits
    assert first.title_highlight == "<mark>Graph</mark> Neural Networks"
    assert first.abstract_highlights == ["We study <mark>graphs</mark>."]
    assert first.published_date == datetime(2026, 9, 4, 23, 53, 21, tzinfo=UTC)
    assert first.score == 12.5
    assert second.title_highlight is None
    assert second.abstract_highlights == []


def test_vector_search_filters_inside_knn_and_returns_one_chunk_per_paper():
    query = SearchQuery(q="agents", categories=["cs.AI"], published_from=date(2026, 9, 1))
    body = build_vector_body([0.1, 0.2], query, papers=20)

    knn = body["query"]["knn"]["embedding"]
    assert knn["vector"] == [0.1, 0.2]
    assert knn["k"] >= body["size"] == 20  # more chunks than papers: a paper can own many of the nearest chunks
    assert knn["filter"] == {
        "bool": {"filter": [{"terms": {"categories": ["cs.AI"]}}, {"range": {"published_date": {"gte": "2026-09-01"}}}]}
    }
    assert body["collapse"] == {"field": "arxiv_id"}
    assert "embedding" not in body["_source"]


def test_vector_search_without_filters_has_no_filter():
    assert "filter" not in build_vector_body([0.1], SearchQuery(q="agents"), papers=10)["query"]["knn"]["embedding"]


def test_vector_hits_carry_the_best_chunk_and_its_score():
    response = {
        "hits": {
            "hits": [
                {
                    "_score": 0.87,
                    "_source": {"arxiv_id": "2609.00513", "chunk_index": 0, "section": "Abstract", "text": "We study RAG."},
                }
            ]
        }
    }

    [hit] = parse_vector_response(response)

    assert (hit.arxiv_id, hit.section, hit.score) == ("2609.00513", "Abstract", 0.87)
