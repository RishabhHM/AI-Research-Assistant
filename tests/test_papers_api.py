from datetime import UTC, datetime

import pytest
from src.dependencies import get_db_session
from src.main import app
from src.models.paper import PdfStatus


@pytest.fixture
def repo(mocker):
    """Papers endpoints with a fake repository and no database: tests routing and validation, not SQL."""
    app.dependency_overrides[get_db_session] = lambda: None
    yield mocker.patch("src.routers.papers.PaperRepository").return_value
    app.dependency_overrides.clear()


def test_stats_route_is_not_read_as_a_paper_id(client, repo):
    repo.stats.return_value = {
        "total_papers": 3,
        "by_status": {"parsed": 2, "pending": 1},
        "retries_exhausted": 0,
        "latest_published_date": datetime(2026, 10, 27, tzinfo=UTC),
    }
    response = client.get("/api/v1/papers/stats")
    assert response.status_code == 200
    assert response.json()["by_status"] == {"parsed": 2, "pending": 1}


def test_unknown_status_filter_is_rejected(client, repo):
    assert client.get("/api/v1/papers", params={"status": "bogus"}).status_code == 422
    repo.get_all.assert_not_called()


def test_status_filter_reaches_the_repository(client, repo):
    repo.get_all.return_value = []
    assert client.get("/api/v1/papers", params={"status": "parsed"}).status_code == 200
    repo.get_all.assert_called_once_with(limit=100, offset=0, pdf_status=PdfStatus.parsed)


def test_version_suffix_is_stripped_before_lookup(client, repo):
    repo.get_by_arxiv_id.return_value = None
    assert client.get("/api/v1/papers/1810.04805v2").status_code == 404
    repo.get_by_arxiv_id.assert_called_once_with("1810.04805", with_sections=True)
