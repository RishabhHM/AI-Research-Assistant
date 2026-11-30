"""Reciprocal rank fusion: merge ranked lists using ranks only, so BM25 and cosine scores never need a common scale."""

from collections import defaultdict
from collections.abc import Sequence

RRF_K = 60  # from the original RRF paper, and OpenSearch's default: stops first place from swamping everything


def reciprocal_rank_fusion(rankings: Sequence[Sequence[str]], k: int = RRF_K) -> list[tuple[str, float]]:
    """
    Each list adds 1 / (k + rank) to every id in it (rank counted from 1); ids are returned best first.

    Ties go to the id with the better single rank, then by id, so the order never depends on dict order.
    """
    scores: dict[str, float] = defaultdict(float)
    best_rank: dict[str, int] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] += 1 / (k + rank)
            best_rank[item] = min(best_rank.get(item, rank), rank)
    return sorted(scores.items(), key=lambda pair: (-pair[1], best_rank[pair[0]], pair[0]))
