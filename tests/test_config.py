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
