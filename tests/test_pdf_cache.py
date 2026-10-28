from src.services.pdf_cache import PdfCache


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
