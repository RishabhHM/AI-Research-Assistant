import pytest
from src.services.fusion import RRF_K, reciprocal_rank_fusion


def test_a_paper_in_both_lists_beats_one_that_tops_only_one():
    fused = reciprocal_rank_fusion([["A", "B"], ["B", "C"]])

    assert [item for item, _ in fused] == ["B", "A", "C"]
    assert fused[0][1] == pytest.approx(1 / (RRF_K + 2) + 1 / (RRF_K + 1))  # 2nd in one list, 1st in the other


def test_ties_go_to_the_better_single_rank_then_the_id():
    # A and B are each 1st in one list (equal scores); C and D both 2nd once: the order must not depend on input order.
    assert [item for item, _ in reciprocal_rank_fusion([["B", "D"], ["A", "C"]])] == ["A", "B", "C", "D"]


def test_no_results_fuse_to_nothing():
    assert reciprocal_rank_fusion([[], []]) == []
