import pytest
from pydantic import ValidationError
from src.config import ChunkSettings
from src.services.chunking import chunk_paper

SETTINGS = ChunkSettings(target_words=400, overlap_words=50, min_words=80)
TITLE = "A Study of Things"


def words(prefix: str, n: int) -> str:
    """Numbered words (a0 a1 a2 ...) so overlaps can be checked word by word."""
    return " ".join(f"{prefix}{i}" for i in range(n))


def section(title: str, n: int, prefix: str = "w") -> dict:
    return {"title": title, "text": words(prefix, n)}


def test_unparsed_paper_gets_just_the_abstract_chunk():
    chunks = chunk_paper(TITLE, "We study things.", None, SETTINGS)

    assert [(c.index, c.section, c.text) for c in chunks] == [(0, "Abstract", "We study things.")]


def test_front_matter_references_and_appendices_are_dropped():
    sections = [
        section(TITLE, 30),  # Docling's title block (the author list)
        section("Abstract", 150),  # duplicate of the arXiv abstract
        section("1 Introduction", 200),
        section("7 References", 800),
        section("A Prompt Templates", 300),  # appendix, after References
    ]

    chunks = chunk_paper(TITLE, "We study things.", sections, SETTINGS)

    assert [c.section for c in chunks] == ["Abstract", "1 Introduction"]
    assert chunks[0].text == "We study things."  # the abstract comes from arXiv, not from Docling


def test_small_section_is_merged_into_the_next_with_both_headings():
    sections = [section("3 Methodology", 59, "m"), section("3.1 Graph", 300, "g")]

    (_, method) = chunk_paper(TITLE, "x", sections, SETTINGS)

    assert method.section == "3 Methodology / 3.1 Graph"
    assert method.word_count == 359


def test_small_last_section_joins_the_one_before():
    (_, body) = chunk_paper(TITLE, "x", [section("5 Results", 200), section("6 Conclusion", 30)], SETTINGS)

    assert (body.section, body.word_count) == ("5 Results / 6 Conclusion", 230)


def test_section_up_to_a_quarter_over_target_stays_whole():
    chunks = chunk_paper(TITLE, "x", [section("2 Method", 500)], SETTINGS)

    assert [c.word_count for c in chunks[1:]] == [500]


def test_long_section_is_split_into_overlapping_windows():
    chunks = chunk_paper(TITLE, "x", [section("1 Introduction", 1000)], SETTINGS)[1:]

    assert [c.word_count for c in chunks] == [400, 400, 300]
    first, second = chunks[0].text.split(), chunks[1].text.split()
    assert first[-50:] == second[:50]  # consecutive windows share exactly 50 words
    assert {c.section for c in chunks} == {"1 Introduction"}


def test_split_never_leaves_a_tail_smaller_than_min_words():
    chunks = chunk_paper(TITLE, "x", [section("1 Introduction", 820)], SETTINGS)[1:]

    assert [c.word_count for c in chunks] == [400, 470]  # 70 leftover words stay in the last window


def test_chunk_indices_are_consecutive():
    sections = [section("1 Introduction", 1000), section("2 Method", 300)]

    assert [c.index for c in chunk_paper(TITLE, "x", sections, SETTINGS)] == [0, 1, 2, 3, 4]


def test_overlap_must_be_smaller_than_target():
    with pytest.raises(ValidationError):
        ChunkSettings(target_words=100, overlap_words=100)


def test_markdown_table_rules_are_dropped_but_cell_values_kept():
    table = "| Model | Score |\n|-------|------:|\n| GPT | 0.82 |\n" + "|" + "-" * 300 + "|"
    chunks = chunk_paper(TITLE, "Abstract.", [{"title": "Results", "text": table + " " + words("w", 100)}], SETTINGS)
    assert chunks[1].text.startswith("Model Score GPT 0.82 w0")
    assert "--" not in chunks[1].text and "|" not in chunks[1].text
