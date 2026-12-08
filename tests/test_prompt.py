from src.services.prompt import (
    REFUSAL,
    SYSTEM_PROMPT,
    Passage,
    build_prompt,
    estimate_tokens,
    parse_answer,
)

PASSAGES = [
    Passage(arxiv_id=f"2609.0000{i}", title=f"Paper {i}", section="2 Method", text=f"Passage {i} text.") for i in range(1, 6)
]


def test_passages_are_numbered_in_rank_order_with_title_and_section_and_the_question_last():
    prompt = build_prompt("How?", PASSAGES[:2], max_tokens=10_000)

    assert prompt.system == SYSTEM_PROMPT
    assert prompt.user == (
        "Passages:\n\n[1] Paper 1 (2 Method)\nPassage 1 text.\n\n[2] Paper 2 (2 Method)\nPassage 2 text.\n\nQuestion: How?"
    )
    assert prompt.passages == PASSAGES[:2]


def test_the_budget_keeps_whole_passages_and_drops_the_lowest_ranked():
    long = [Passage(arxiv_id=str(i), title=f"T{i}", section="S", text="x" * 3_000) for i in range(5)]  # ~1,000 tokens each
    full = build_prompt("How?", long, max_tokens=100_000)

    prompt = build_prompt("How?", long, max_tokens=full.estimated_tokens - 1)

    assert prompt.passages == long[:4]  # the 5th no longer fits; nothing is cut mid-passage
    assert prompt.estimated_tokens <= full.estimated_tokens - 1


def test_the_first_passage_is_kept_even_over_budget():
    assert len(build_prompt("How?", PASSAGES, max_tokens=1).passages) == 1


def test_citations_are_read_in_order_of_first_use_keeping_their_numbers():
    answer = parse_answer("It halves experts [3]. It needs no retraining [1][3]. Both agree [2, 3].", PASSAGES)

    assert [c.number for c in answer.citations] == [3, 1, 2]
    assert answer.citations[0].passage == PASSAGES[2]
    assert answer.text == "It halves experts [3]. It needs no retraining [1][3]. Both agree [2][3]."
    assert not answer.refused and answer.dropped == []


def test_citations_pointing_at_no_passage_are_removed_and_recorded():
    answer = parse_answer("A claim [7]. Another [2, 9].", PASSAGES)

    assert answer.text == "A claim. Another [2]."
    assert [c.number for c in answer.citations] == [2]
    assert answer.dropped == [7, 9]


def test_a_refusal_has_no_sources_even_with_a_stray_citation():
    answer = parse_answer(f"{REFUSAL} [1]", PASSAGES)

    assert answer.refused and answer.citations == [] and answer.text == REFUSAL


def test_an_uncited_answer_is_not_a_refusal():
    answer = parse_answer("Paper 1 proposes a method.", PASSAGES)

    assert answer.citations == [] and not answer.refused


def test_the_prompt_asks_for_exactly_the_refusal_the_parser_recognises():
    assert REFUSAL in SYSTEM_PROMPT


def test_token_estimate_never_counts_fewer_than_one_token_per_three_characters():
    assert estimate_tokens("x" * 300) >= 100
