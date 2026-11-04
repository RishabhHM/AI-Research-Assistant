import os
from datetime import UTC, datetime, timedelta

from src.services.pdf_cache import PdfCache

NOW = datetime(2026, 11, 4, 12, 0, tzinfo=UTC)


def _age(path, days):
    timestamp = (NOW - timedelta(days=days)).timestamp()
    os.utime(path, (timestamp, timestamp))


def test_file_names_are_per_version_and_handle_old_ids(tmp_path):
    cache = PdfCache(tmp_path)

    assert cache.path_for("https://arxiv.org/pdf/1810.04805v2").name == "1810.04805v2.pdf"
    assert cache.path_for("https://arxiv.org/pdf/cs/0112017v1").name == "cs_0112017v1.pdf"


def test_put_then_get_leaves_no_temp_files(tmp_path):
    cache = PdfCache(tmp_path)

    path = cache.put("https://arxiv.org/pdf/1810.04805v2", b"%PDF-1.5 test")

    assert cache.get("https://arxiv.org/pdf/1810.04805v2") == path
    assert path.read_bytes() == b"%PDF-1.5 test"
    assert list(tmp_path.glob("*.part")) == []


def test_get_misses_other_versions(tmp_path):
    cache = PdfCache(tmp_path)
    cache.put("https://arxiv.org/pdf/1810.04805v1", b"%PDF-old")

    assert cache.get("https://arxiv.org/pdf/1810.04805v2") is None


def test_prune_deletes_only_old_pdf_and_part_files(tmp_path):
    cache = PdfCache(tmp_path)
    old = cache.put("https://arxiv.org/pdf/old", b"%PDF-old")
    new = cache.put("https://arxiv.org/pdf/new", b"%PDF-new")
    leftover = tmp_path / "crash.part"
    leftover.write_bytes(b"half")
    other = tmp_path / "notes.txt"
    other.write_text("keep me")
    for path in (old, leftover, other):
        _age(path, 30)
    _age(new, 1)

    files, freed = cache.prune(NOW - timedelta(days=14))

    assert (files, freed) == (2, len(b"%PDF-old") + len(b"half"))
    assert new.exists() and other.exists()
    assert not old.exists() and not leftover.exists()


def test_prune_on_missing_folder_is_a_no_op(tmp_path):
    assert PdfCache(tmp_path / "never-created").prune(NOW) == (0, 0)
