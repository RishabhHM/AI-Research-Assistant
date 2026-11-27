"""Split a paper into chunks for search: one abstract chunk, then chunks of its parsed sections. Pure: no I/O."""

import re
from dataclasses import dataclass
from typing import Any

from src.config import ChunkSettings

# "References", "7 References", "Bibliography": the body ends here. What follows is the reference list and then
# appendices (prompts, examples, commands), which would match queries for the wrong reasons.
_END_OF_BODY = re.compile(r"^\s*(?:[\dIVX]+\.?\s+)?(?:references|bibliography)\s*$", re.IGNORECASE)
# Markdown table rules from Docling ("|------|------|", "|:---:|"): one "word" here, but hundreds of tokens for the
# embedding model (a 400-word chunk of them overflowed its context), and meaningless for BM25 too. Dropped.
_TABLE_RULE = re.compile(r"[|:+=-]*(?:\||[:+=-]{3})[|:+=-]*")
_SPLIT_SLACK = 1.25  # a section up to 25% over the target stays whole: 450 words is one chunk, not 400 + 50

Piece = tuple[str, list[str]]  # (section heading, words)


@dataclass(frozen=True)
class Chunk:
    index: int
    section: str
    text: str
    word_count: int


def chunk_paper(title: str, abstract: str, sections: list[dict[str, Any]] | None, settings: ChunkSettings) -> list[Chunk]:
    """
    The abstract (from arXiv, so every paper has a chunk), then the body sections of the parsed PDF:
    front matter dropped, cut at References, small sections merged into the next, long ones split with overlap.
    """
    pieces: list[Piece] = [("Abstract", abstract.split())]
    pieces += _split_long(_merge_small(_body(title, sections or []), settings.min_words), settings)
    pieces = [(heading, words) for heading, words in pieces if words]
    return [
        Chunk(index=i, section=heading, text=" ".join(words), word_count=len(words)) for i, (heading, words) in enumerate(pieces)
    ]


def _normalise(text: str) -> str:
    return " ".join(text.lower().split())


def _body(title: str, sections: list[dict[str, Any]]) -> list[Piece]:
    body: list[Piece] = []
    for section in sections:
        heading = (section.get("title") or "").strip()
        if _END_OF_BODY.match(heading):
            break
        if _normalise(heading) in {_normalise(title), "abstract"}:
            continue  # Docling's title block (often the author list) and the abstract we already have from arXiv
        words = [word for word in (section.get("text") or "").split() if not _TABLE_RULE.fullmatch(word)]
        if words:
            body.append((heading, words))
    return body


def _join(headings: list[str]) -> str:
    return " / ".join(h for h in headings if h)


def _merge_small(sections: list[Piece], min_words: int) -> list[Piece]:
    """A section under min_words (often just a lead-in like "3 Methodology") is merged into the next one."""
    merged: list[Piece] = []
    headings: list[str] = []
    words: list[str] = []
    for heading, section_words in sections:
        headings.append(heading)
        words += section_words
        if len(words) >= min_words:
            merged.append((_join(headings), words))
            headings, words = [], []
    if words:  # a small last section joins the one before it
        if merged:
            last_heading, last_words = merged[-1]
            merged[-1] = (_join([last_heading, *headings]), last_words + words)
        else:
            merged.append((_join(headings), words))
    return merged


def _split_long(sections: list[Piece], settings: ChunkSettings) -> list[Piece]:
    """Windows of target_words sharing overlap_words; a remainder under min_words stays in the last window."""
    target, overlap = settings.target_words, settings.overlap_words
    pieces: list[Piece] = []
    for heading, words in sections:
        if len(words) <= target * _SPLIT_SLACK:
            pieces.append((heading, words))
            continue
        start = 0
        while True:
            end = start + target
            if len(words) - end < settings.min_words:  # too little left for its own chunk: take it all
                pieces.append((heading, words[start:]))
                break
            pieces.append((heading, words[start:end]))
            start = end - overlap
    return pieces
