import random

import pytest
import scipy.stats

from hybrid import kendall_tau_b, recall_at_k, reciprocal_rank


def test_recall_and_reciprocal_rank():
    ranking = [7, 3, 9, 1]
    assert recall_at_k(ranking, 9) == 1.0
    assert reciprocal_rank(ranking, 9) == pytest.approx(1 / 3)
    assert recall_at_k(ranking, 5) == 0.0 and reciprocal_rank(ranking, 5) == 0.0
    assert recall_at_k(ranking, 9, k=2) == reciprocal_rank(ranking, 9, k=2) == 0.0
    assert recall_at_k(ranking, 9, k=3) == 1.0


def test_kendall_tau_hand_examples():
    assert kendall_tau_b([0, 0, 0], [1, 2, 3]) == 0.0  # no lexical matches
    assert kendall_tau_b([1, 2, 3], [10, 20, 30]) == 1.0
    assert kendall_tau_b([1, 2, 3], [30, 20, 10]) == -1.0
    # One swapped neighbour among 4 items: 5 concordant, 1 discordant pair.
    assert kendall_tau_b([1, 2, 3, 4], [1, 3, 2, 4]) == pytest.approx(4 / 6)
    # A tie in y: 2 concordant pairs, 1 pair tied in y only.
    assert kendall_tau_b([1, 2, 3], [0, 0, 1]) == pytest.approx(2 / (2 * 3) ** 0.5)


def test_kendall_tau_matches_scipy_with_ties():
    rng = random.Random(9)
    for _ in range(50):
        # Include ties on both axes and guarantee nonconstant samples.
        x = [0, 1] + [rng.randrange(4) for _ in range(10)]
        y = [1, 0] + [rng.randrange(3) for _ in range(10)]
        expected = scipy.stats.kendalltau(x, y).statistic
        assert kendall_tau_b(x, y) == pytest.approx(expected)


def test_rank_correlation_rejects_unpaired_scores():
    for x, y in [([1, 2], [1]), ([1], [1, 2])]:
        with pytest.raises(ValueError):
            kendall_tau_b(x, y)


def test_default_cutoff_is_10():
    # Recall@10 and MRR@10 without passing k: in range(20), id 9 is at rank 10
    # (the last place inside) and id 10 at rank 11 (the first place outside).
    ranking = list(range(20))
    assert recall_at_k(ranking, 9) == 1.0 and recall_at_k(ranking, 10) == 0.0
    assert reciprocal_rank(ranking, 9) == pytest.approx(1 / 10)
    assert reciprocal_rank(ranking, 10) == 0.0
