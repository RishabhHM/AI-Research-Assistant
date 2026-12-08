"""Builds the question-answering prompt and reads citations back out of the answer. Pure: no I/O."""

import re
from dataclasses import dataclass

REFUSAL = "The provided papers don't cover this."
CHARS_PER_TOKEN = 3  # llama3 tokens on real chunks: median 5.5 chars, densest 3.3 (Step 3): never under-counts
SYSTEM_PROMPT = (
    "You answer questions about AI research papers using only the numbered passages the user provides.\n"
    "Rules:\n"
    "- End every sentence or list item that states a fact with the number of the passage it comes from, in square "
    "brackets, like [2]. If several passages support it, list them all, like [1][3].\n"
    "- Refer to papers by their passage number, never by their title.\n"
    "- Use only the passages. Do not add outside knowledge.\n"
    f"- If the passages do not answer the question, reply with exactly this sentence and nothing else: {REFUSAL}\n"
    "- At most 150 words."
)  # no example with content: in testing, the 3B model copied one into an unrelated answer
_CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
_TEMPLATE_TOKENS = 20  # passage labels, "Question:" and the model's chat template


@dataclass(frozen=True)
class Passage:
    arxiv_id: str
    title: str
    section: str
    text: str


@dataclass(frozen=True)
class Prompt:
    system: str
    user: str
    passages: list[Passage]  # the ones that fit, numbered from 1 in this order
    estimated_tokens: int


@dataclass(frozen=True)
class Citation:
    number: int
    passage: Passage


@dataclass(frozen=True)
class Answer:
    text: str  # with citations that point nowhere removed
    citations: list[Citation]  # cited passages, in order of first citation
    refused: bool
    dropped: list[int]  # citation numbers that matched no passage


def estimate_tokens(text: str) -> int:
    return len(text) // CHARS_PER_TOKEN + 1


def build_prompt(question: str, passages: list[Passage], max_tokens: int) -> Prompt:
    """Whole passages in rank order while the estimate fits max_tokens (always at least the first)."""
    used = estimate_tokens(SYSTEM_PROMPT) + estimate_tokens(question) + _TEMPLATE_TOKENS
    kept: list[Passage] = []
    blocks: list[str] = []
    for passage in passages:
        block = f"[{len(kept) + 1}] {passage.title} ({passage.section})\n{passage.text}"
        cost = estimate_tokens(block)
        if kept and used + cost > max_tokens:
            break  # whole passages only: a passage cut mid-text could be cited for what it no longer says
        kept.append(passage)
        blocks.append(block)
        used += cost
    user = "Passages:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}"
    return Prompt(system=SYSTEM_PROMPT, user=user, passages=kept, estimated_tokens=used)


def parse_answer(text: str, passages: list[Passage]) -> Answer:
    """Read the citations back: keep those pointing at a passage, remove the rest. A refusal cites nothing."""
    if REFUSAL.lower().rstrip(".") in text.lower():
        return Answer(text=REFUSAL, citations=[], refused=True, dropped=[])
    valid = range(1, len(passages) + 1)
    dropped: list[int] = []
    order: list[int] = []

    def keep_valid(match: re.Match[str]) -> str:
        numbers = [int(n) for n in match.group(1).split(",")]
        good = [n for n in numbers if n in valid]
        dropped.extend(n for n in numbers if n not in valid)
        order.extend(n for n in good if n not in order)
        return "".join(f"[{n}]" for n in good)  # "[1, 3]" becomes "[1][3]"

    cleaned = re.sub(r" +([.,;:])", r"\1", _CITATION.sub(keep_valid, text)).strip()  # no stray space where one was removed
    return Answer(text=cleaned, citations=[Citation(n, passages[n - 1]) for n in order], refused=False, dropped=dropped)
