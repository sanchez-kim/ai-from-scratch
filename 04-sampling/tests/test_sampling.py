import math
import random

from sampling import min_p, ranked, run_chain, sample, softmax, temperature, top_k, top_p


class Draw(random.Random):
    """Supply an exact point on the sampling interval."""

    def __init__(self, value):
        super().__init__(0)
        self.value = value

    def random(self):
        return self.value


def from_probs(probs):
    # log(p) works as a logit: softmax() gives the same p back.
    return [(tok, math.log(p)) for tok, p in enumerate(probs)]


def test_temperature_to_zero_becomes_argmax():
    cands = [(0, 1.0), (1, 2.0), (2, 0.5), (3, 1.9)]
    # Gap between the top two logits is 0.1, so at T=0.01 the ratio is e^10.
    assert dict(softmax(temperature(cands, 0.01)))[1] > 0.9999
    # T=0 is the limit itself: only the argmax survives, every draw picks it.
    assert temperature(cands, 0) == [(1, 2.0)]
    for u in (0.0, math.nextafter(1.0, 0.0)):
        assert sample(cands, [("temperature", 0)], Draw(u)) == 1


def test_top_p_keeps_the_smallest_set_that_reaches_p():
    # The input is unordered. A filter must keep the original logits.
    a, b, c, d = from_probs([0.5, 0.3, 0.15, 0.05])
    shuffled = [c, b, d, a]
    assert top_p(shuffled, 0.79) == [a, b]
    assert top_p(shuffled, 0.81) == [a, b, c]
    assert top_p(shuffled, 1.0) == shuffled
    # Two identical logits give an exact boundary in binary arithmetic.
    assert top_p([(2, 0.0), (1, 0.0)], 0.5) == [(1, 0.0)]
    assert top_p([a, b], 0.6) == [a]  # 0.5 / (0.5 + 0.3) = 0.625


def test_temperature_before_or_after_top_p_changes_the_survivors():
    cands = from_probs([0.6, 0.25, 0.1, 0.05])
    first = run_chain(cands, [("temperature", 0.5), ("top_p", 0.9)])
    last = run_chain(cands, [("top_p", 0.9), ("temperature", 0.5)])
    # T=0.5 squares the probabilities: 0.83, 0.14, ... -> 0.9 is reached in 2.
    # Without it: 0.6 + 0.25 = 0.85 < 0.9, so a third token is needed.
    assert [tok for tok, _ in first] == [0, 1]
    assert [tok for tok, _ in last] == [0, 1, 2]
    # At T=1 the order cannot matter.
    assert run_chain(cands, [("temperature", 1.0), ("top_p", 0.9)]) == \
        run_chain(cands, [("top_p", 0.9), ("temperature", 1.0)])


def test_same_survivors_give_the_same_final_distribution():
    # Temperature 1/2 squares the weights. The top three are proportional
    # to 16, 9 and 4 regardless of the order of these two operations.
    cands = from_probs([0.4, 0.3, 0.2, 0.1])
    chain = [("temperature", 0.5), ("top_k", 3)]
    for steps in (chain, chain[::-1]):
        result = softmax(run_chain(cands, steps))
        assert [tok for tok, _ in result] == [0, 1, 2]
        for (_, actual), weight in zip(result, [16, 9, 4], strict=True):
            assert math.isclose(actual, weight / 29, rel_tol=1e-12)


def test_top_k_keeps_the_best_k_with_logits_unchanged():
    cands = from_probs([0.4, 0.3, 0.2, 0.1])
    # Exactly k survivors, the highest ones, in rank order, logits not rescaled.
    assert top_k(cands, 2) == [cands[0], cands[1]]
    assert top_k(cands, 1) == [cands[0]]
    assert top_k(cands, 4) == cands
    # k = 0 means "off": everything stays.
    assert top_k(cands, 0) == cands
    # Input order does not matter: the best two are still found.
    shuffled = [cands[2], cands[0], cands[3], cands[1]]
    assert top_k(shuffled, 2) == [cands[0], cands[1]]


def test_min_p_cutoff_is_a_fraction_of_the_top_probability():
    # Top probability 0.5, p = 0.2: cutoff 0.2 * 0.5 = 0.1.
    # Keep 0.5, 0.3, 0.15. Drop 0.05 (< 0.1).
    cands = from_probs([0.5, 0.3, 0.15, 0.05])
    assert [tok for tok, _ in min_p(cands, 0.2)] == [0, 1, 2]
    # A larger p raises the cutoff: p = 0.5 -> 0.25, keeps 0.5 and 0.3 only.
    assert [tok for tok, _ in min_p(cands, 0.5)] == [0, 1]
    # Boundary: top 0.5, p = 0.5 -> cutoff 0.25. A token at exactly 0.25 stays.
    tie = from_probs([0.5, 0.25, 0.25])
    assert [tok for tok, _ in min_p(tie, 0.5)] == [0, 1, 2]
    # The top token always survives, even at p = 1.
    assert [tok for tok, _ in min_p(cands, 1.0)] == [0]
    # p = 0 turns the filter off.
    assert min_p(cands, 0) == cands
    # min_p = 0.5 keeps both 0.5 and 0.3. A top_p of 0.5 would keep just one.
    assert run_chain(cands[::-1], [("min_p", 0.5)]) == cands[:2]


def test_sample_follows_the_survivor_probabilities():
    # Make the random draws straddle the *renormalised* boundary. Top-2
    # keeps tokens 1 and 2 with weights 5/8 and 3/8, in that order.
    cands = from_probs([0.2, 0.5, 0.3])
    for draw, expected in [(0.0, 1), (0.624, 1), (0.626, 2), (0.999, 2)]:
        assert sample(cands, [("top_k", 2)], Draw(draw)) == expected
    # Identical seeds must replay a full stream, including after the first draw.
    rng = random.Random(30)
    draws = [sample(cands, [], rng) for _ in range(24)]
    rng = random.Random(30)
    uniforms = [rng.random() for _ in draws]
    assert draws == [0 if u < 0.2 else 1 if u < 0.7 else 2 for u in uniforms]


def test_equal_logits_rank_by_lower_token_id():
    tied = [(5, 1.0), (2, 1.0), (9, 1.0), (1, 0.0)]
    assert [tok for tok, _ in ranked(tied)] == [2, 5, 9, 1]
    assert [tok for tok, _ in top_k(tied, 2)] == [2, 5]
    for t in (0, -1):
        assert temperature(tied, t) == temperature(list(reversed(tied)), t) == [(2, 1.0)]


def test_softmax_does_not_overflow_on_large_logits():
    # exp(1000) overflows a float. Only the gaps between logits may matter.
    assert softmax([(0, 1000.0), (1, 1000.0)]) == [(0, 0.5), (1, 0.5)]
    # Gap of 1: e / (e + 1) = 0.7310586, 1 / (e + 1) = 0.2689414.
    (_, a), (_, b) = softmax([(0, 1001.0), (1, 1000.0)])
    assert abs(a - 0.7310586) < 1e-6 and abs(b - 0.2689414) < 1e-6


def test_softmax_handles_a_logit_gap_wider_than_exp_can_hold():
    # Gap 1000: exp(1000) overflows, exp(-1000) underflows to exactly 0.0.
    # Shifting by the largest logit gives exp(0) = 1 and exp(-1000) = 0.
    # Shifting by the smallest would need exp(1000) and raise OverflowError.
    assert softmax([(0, 1000.0), (1, 0.0)]) == [(0, 1.0), (1, 0.0)]
