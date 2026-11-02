from datetime import UTC, date, datetime

from src.services.ingestion import resolve_window

NOW = datetime(2026, 10, 20, 9, 30, tzinfo=UTC)


def test_target_date_fetches_exactly_that_day():
    assert resolve_window("2026-09-01", None, NOW, 5) == (date(2026, 9, 1), date(2026, 9, 1))


def test_scheduled_run_looks_back_from_its_logical_date():
    logical = datetime(2026, 10, 13, 6, 0, tzinfo=UTC)  # a Tuesday
    assert resolve_window(None, logical, NOW, 5) == (date(2026, 10, 8), date(2026, 10, 13))


def test_tuesday_window_reaches_friday_submissions():
    # Friday-afternoon submissions are announced Monday evening ET, so the Tuesday run must cover Friday.
    start, _ = resolve_window(None, datetime(2026, 10, 13, 6, 0, tzinfo=UTC), NOW, 5)
    assert start <= date(2026, 10, 9)  # Friday


def test_manual_run_without_logical_date_uses_now():
    assert resolve_window(None, None, NOW, 5) == (date(2026, 10, 15), date(2026, 10, 20))
