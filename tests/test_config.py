import pytest
from pydantic import ValidationError
from src.config import Settings


def test_arxiv_settings_read_nested_env(monkeypatch):
    monkeypatch.setenv("ARXIV__MAX_RESULTS", "5")
    settings = Settings(_env_file=None)
    assert settings.arxiv.max_results == 5
    assert settings.arxiv.rate_limit_delay == 3.0  # untouched fields keep their defaults


def test_rate_limit_below_arxiv_minimum_is_rejected(monkeypatch):
    monkeypatch.setenv("ARXIV__RATE_LIMIT_DELAY", "1")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)
