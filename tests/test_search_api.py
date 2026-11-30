from datetime import UTC, date, datetime

import pytest
from opensearchpy.exceptions import ConnectionError as OpenSearchConnectionError
from opensearchpy.exceptions import NotFoundError
from src.dependencies import get_embedder, get_opensearch
from src.main import app
from src.schemas.search import SearchHit, SearchQuery, SearchResults


@pytest.fixture
def opensearch(mocker):
    """The search endpoint with a fake OpenSearch client: tests HTTP behaviour, not OpenSearch."""
    fake = mocker.Mock()
    fake.search.return_value = SearchResults(total=0, hits=[])
    app.dependency_overrides[get_opensearch] = lambda: fake
    app.dependency_overrides[get_embedder] = lambda: mocker.Mock()  # tests run without startup, so no real one exists
    yield fake
    app.dependency_overrides.clear()


def test_query_parameters_reach_the_search_as_a_validated_query(client, opensearch):
    params = {
        "q": "  agents ",
        "categories": ["cs.AI", "cs.LG"],  # repeated parameter
        "published_from": "2026-09-01",
        "sort": "date",
        "size": 5,
        "offset": 10,
    }

    assert client.get("/api/v1/search", params=params).status_code == 200
    opensearch.search.assert_called_once_with(
        SearchQuery(q="agents", categories=["cs.AI", "cs.LG"], published_from=date(2026, 9, 1), sort="date", size=5, offset=10)
    )


def test_hits_are_returned_with_scores_and_highlights(client, opensearch):
    opensearch.search.return_value = SearchResults(
        total=1,
        hits=[
            SearchHit(
                arxiv_id="2609.00001",
                title="Graph Neural Networks",
                authors=["Ada Lovelace"],
                abstract="We study graphs.",
                categories=["cs.LG"],
                published_date=datetime(2026, 9, 4, 23, 53, tzinfo=UTC),
                pdf_url="https://arxiv.org/pdf/2609.00001v1",
                score=12.5,
                title_highlight="<mark>Graph</mark> Neural Networks",
            )
        ],
    )

    body = client.get("/api/v1/search", params={"q": "graph"}).json()

    assert body["total"] == 1
    hit = body["hits"][0]
    assert (hit["score"], hit["title_highlight"], hit["abstract_highlights"]) == (12.5, "<mark>Graph</mark> Neural Networks", [])
    assert hit["published_date"].startswith("2026-09-04T23:53")


@pytest.mark.parametrize(
    "params",
    [
        {},  # q is required
        {"q": "   "},
        {"q": "agents", "size": 51},
        {"q": "agents", "offset": 9_995, "size": 10},  # model_validator error must be a 422, not a 500
        {"q": "agents", "published_from": "2026-09-05", "published_to": "2026-09-01"},
        {"q": "agents", "sort": "newest"},
    ],
)
def test_invalid_requests_are_rejected_before_searching(client, opensearch, params):
    assert client.get("/api/v1/search", params=params).status_code == 422
    opensearch.search.assert_not_called()


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (NotFoundError(404, "index_not_found_exception", {}), "Search index not built yet"),
        (OpenSearchConnectionError("N/A", "Connection refused", Exception("refused")), "temporarily unavailable"),
    ],
)
def test_unavailable_search_is_a_503_with_a_reason(client, opensearch, error, message):
    opensearch.search.side_effect = error

    response = client.get("/api/v1/search", params={"q": "agents"})

    assert response.status_code == 503
    assert message in response.json()["detail"]


def test_other_errors_are_not_disguised_as_503(client, opensearch):
    # A bug on our side (e.g. a malformed query) must surface as a 500, not blame OpenSearch.
    opensearch.search.side_effect = RuntimeError("bug")

    with pytest.raises(RuntimeError):
        client.get("/api/v1/search", params={"q": "agents"})
