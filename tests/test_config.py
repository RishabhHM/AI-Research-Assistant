import pytest
from pydantic import ValidationError
from src.config import ArxivSettings, Settings


def test_arxiv_defaults(monkeypatch):
    monkeypatch.delenv("ARXIV__RATE_LIMIT_DELAY", raising=False)
    settings = Settings(_env_file=None)

    assert settings.arxiv.search_category == "cs.AI"
    assert settings.arxiv.rate_limit_delay == 3.0


def test_rate_limit_below_arxiv_minimum_is_rejected():
    with pytest.raises(ValidationError):
        ArxivSettings(rate_limit_delay=2.0)


def test_opensearch_defaults(monkeypatch):
    monkeypatch.delenv("OPENSEARCH__HOST", raising=False)
    settings = Settings(_env_file=None)

    assert settings.opensearch.host == "http://localhost:9200"
    assert settings.opensearch.index_alias == "arxiv-papers"


def test_opensearch_host_from_nested_env(monkeypatch):
    monkeypatch.setenv("OPENSEARCH__HOST", "http://opensearch:9200")

    assert Settings(_env_file=None).opensearch.host == "http://opensearch:9200"
