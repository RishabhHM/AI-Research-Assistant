from datetime import date

import pytest
from pydantic import ValidationError
from src.schemas.search import SearchQuery
from src.services.opensearch.query import build_search_body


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
