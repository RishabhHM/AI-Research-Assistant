from datetime import UTC, date, datetime

import pytest
from opensearchpy.exceptions import ConnectionError as OpenSearchConnectionError
from opensearchpy.exceptions import NotFoundError
from src.dependencies import get_embedder, get_opensearch
from src.main import app
from src.schemas.search import MAX_FUSION_WINDOW, ChunkHit, SearchHit, SearchQuery, SearchResults
from src.services.embeddings import EmbeddingUnavailable
from src.services.opensearch.query import RESULT_FIELDS


@pytest.fixture
def opensearch(mocker):
    """The search endpoint with a fake OpenSearch client: tests HTTP behaviour, not OpenSearch."""
    fake = mocker.Mock()
    fake.search.return_value = SearchResults(total=0, hits=[])
    app.dependency_overrides[get_opensearch] = lambda: fake
    app.dependency_overrides[get_embedder] = lambda: mocker.Mock()  # tests run without startup, so no real one exists
    yield fake
    app.dependency_overrides.clear()


@pytest.fixture
def embedder(mocker, opensearch):
    """A fake embedding client (after `opensearch`, so this override replaces that fixture's placeholder)."""
    fake = mocker.Mock()
    fake.embed_query.return_value = [0.1, 0.2]
    app.dependency_overrides[get_embedder] = lambda: fake
    return fake


def paper(arxiv_id: str, score: float = 1.0, **extra) -> SearchHit:
    return SearchHit(
        arxiv_id=arxiv_id,
        title=f"Paper {arxiv_id}",
        authors=["Ada Lovelace"],
        abstract="An abstract.",
        categories=["cs.AI"],
        published_date=datetime(2026, 9, 1, tzinfo=UTC),
        pdf_url=f"https://arxiv.org/pdf/{arxiv_id}v1",
        score=score,
        **extra,
    )


def chunk(arxiv_id: str, score: float, text: str = "A chunk.") -> ChunkHit:
    return ChunkHit(arxiv_id=arxiv_id, chunk_index=3, section="2 Method", text=text, score=score)


def source(arxiv_id: str) -> dict:
    return paper(arxiv_id).model_dump(include=set(RESULT_FIELDS), mode="json")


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

    body = client.get("/api/v1/search", params={"q": "graph", "mode": "bm25"}).json()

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
        {"q": "agents", "mode": "vector", "sort": "date"},  # no cut-off, so "newest" would be arbitrary
        {"q": "agents", "mode": "hybrid", "offset": 95, "size": 10},  # past the fixed window
        {"q": "agents", "mode": "semantic"},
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

    response = client.get("/api/v1/search", params={"q": "agents", "mode": "bm25"})

    assert response.status_code == 503
    assert message in response.json()["detail"]


def test_other_errors_are_not_disguised_as_503(client, opensearch):
    # A bug on our side (e.g. a malformed query) must surface as a 500, not blame OpenSearch.
    opensearch.search.side_effect = RuntimeError("bug")

    with pytest.raises(RuntimeError):
        client.get("/api/v1/search", params={"q": "agents", "mode": "bm25"})


def test_bm25_never_calls_the_embedding_model(client, opensearch, embedder):
    assert client.get("/api/v1/search", params={"q": "agents", "mode": "bm25"}).status_code == 200
    embedder.embed_query.assert_not_called()  # this is what keeps bm25 working when Ollama is down


def test_hybrid_ranks_papers_both_searches_found_first(client, opensearch, embedder):
    opensearch.search.return_value = SearchResults(
        total=2, hits=[paper("A", 9.0), paper("B", 8.0, title_highlight="<mark>B</mark>")]
    )
    opensearch.vector_search.return_value = [chunk("B", 0.9), chunk("C", 0.8)]
    opensearch.get_papers.return_value = {"C": source("C")}

    body = client.get("/api/v1/search", params={"q": "agents", "mode": "hybrid"}).json()

    assert body["mode"] == "hybrid" and body["total"] == 3
    assert [h["arxiv_id"] for h in body["hits"]] == ["B", "A", "C"]
    b, a, c = body["hits"]
    assert b["score"] == pytest.approx(1 / 62 + 1 / 61)  # 2nd in BM25, 1st in vector
    assert b["title_highlight"] == "<mark>B</mark>"  # BM25 highlights survive fusion
    assert b["matched_chunk"] == {"section": "2 Method", "snippet": "A chunk."}
    assert a["matched_chunk"] is None  # BM25 only
    assert c["title"] == "Paper C"  # vector only: filled in from the papers index
    opensearch.get_papers.assert_called_once_with(["C"])  # only the vector-only paper on this page is fetched


def test_vector_and_hybrid_page_through_one_fixed_ranking(client, opensearch, embedder):
    opensearch.search.return_value = SearchResults(total=2, hits=[paper("A"), paper("B")])
    opensearch.vector_search.return_value = [chunk("B", 0.9), chunk("C", 0.8)]
    opensearch.get_papers.return_value = {"C": source("C")}

    body = client.get("/api/v1/search", params={"q": "agents", "mode": "hybrid", "offset": 1, "size": 1}).json()

    assert [h["arxiv_id"] for h in body["hits"]] == ["A"]  # 2nd of B, A, C
    bm25_query = opensearch.search.call_args.args[0]
    assert (bm25_query.offset, bm25_query.size) == (0, MAX_FUSION_WINDOW)  # not offset + size
    assert opensearch.vector_search.call_args.kwargs["papers"] == MAX_FUSION_WINDOW


def test_vector_mode_ranks_by_similarity_and_skips_papers_missing_from_the_papers_index(client, opensearch, embedder):
    opensearch.vector_search.return_value = [chunk("A", 0.9), chunk("GONE", 0.8), chunk("C", 0.7)]
    opensearch.get_papers.return_value = {"A": source("A"), "C": source("C")}  # GONE: indices briefly out of step

    body = client.get("/api/v1/search", params={"q": "agents", "mode": "vector"}).json()

    assert [(h["arxiv_id"], h["score"]) for h in body["hits"]] == [("A", 0.9), ("C", 0.7)]
    opensearch.search.assert_not_called()


@pytest.mark.parametrize("mode", ["vector", "hybrid"])
def test_vector_modes_are_a_503_with_a_hint_when_the_model_is_down(client, opensearch, embedder, mode):
    embedder.embed_query.side_effect = EmbeddingUnavailable("Ollama unreachable")

    response = client.get("/api/v1/search", params={"q": "agents", "mode": mode})

    assert response.status_code == 503
    assert "mode=bm25 still works" in response.json()["detail"]


def test_hybrid_is_the_default_but_sort_by_date_defaults_to_bm25(client, opensearch, embedder):
    opensearch.vector_search.return_value = []

    assert client.get("/api/v1/search", params={"q": "agents"}).json()["mode"] == "hybrid"
    assert client.get("/api/v1/search", params={"q": "agents", "sort": "date"}).status_code == 200  # not a 422
    assert opensearch.search.call_args.args[0].mode == "bm25"


def test_default_search_falls_back_to_bm25_visibly_when_the_model_is_down(client, opensearch, embedder):
    embedder.embed_query.side_effect = EmbeddingUnavailable("Ollama unreachable")
    opensearch.search.return_value = SearchResults(total=1, hits=[paper("A")])

    response = client.get("/api/v1/search", params={"q": "agents"})  # no mode: the caller didn't ask for hybrid

    assert response.status_code == 200
    assert response.json()["mode"] == "bm25"  # the response says what was actually done
    assert [h["arxiv_id"] for h in response.json()["hits"]] == ["A"]
