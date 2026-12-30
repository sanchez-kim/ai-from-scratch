import math
import random

import pytest

from kvcache.cache import (
    KVCache,
    TinyAttention,
    decode_with_cache,
    decode_without_cache,
    extend_cached,
    matvec,
    reusable_prefix_length,
    softmax,
    weighted_sum,
)

DIM = 4
VOCAB = ["the", "cat", "dog", "sat", "on", "mat"]


class CountingAttention(TinyAttention):
    """TinyAttention that also counts how many times it projected a token."""

    def __init__(self, *args):
        super().__init__(*args)
        self.projections = 0

    def project(self, token):
        self.projections += 1
        return super().project(token)


def build_model(seed=7):
    # A private Random instance, so every call builds the same weights and the
    # two decode paths can be compared value by value.
    rng = random.Random(seed)

    def row():
        return [round(rng.uniform(-1, 1), 4) for _ in range(DIM)]

    embeddings = {token: row() for token in VOCAB}
    wq, wk, wv = ([row() for _ in range(DIM)] for _ in range(3))
    return CountingAttention(embeddings, wq, wk, wv)


def close(a, b, tol=1e-9):
    return len(a) == len(b) and all(abs(x - y) <= tol for x, y in zip(a, b))


def test_cache_gives_identical_outputs_with_fewer_projections():
    tokens = ["the", "cat", "sat", "on", "the", "mat"]

    slow = build_model()
    full = decode_without_cache(slow, tokens)

    fast = build_model()
    cache = KVCache()
    cached = decode_with_cache(fast, tokens, cache)

    # Every position must match, not just the last one. A cache that only
    # gets the final token right is a coincidence, not a cache.
    assert len(cached) == len(full) == len(cache) == len(tokens)
    for i, (a, b) in enumerate(zip(full, cached, strict=True)):
        assert close(a, b), f"position {i} differs"

    # Positions see different prefixes, so their outputs differ. If they were
    # all equal, attend() would be looking at a single key.
    assert not close(full[0], full[1])
    assert not close(full[1], full[2])

    # Feeding one token per call, as real decoding does, must agree too.
    stepper = build_model()
    step_cache = KVCache()
    stepwise = []
    for token in tokens:
        stepwise += decode_with_cache(stepper, [token], step_cache)
    for a, b in zip(full, stepwise, strict=True):
        assert close(a, b)

    # Same values, less work: 6 projections against 1 + 2 + ... + 6 = 21.
    assert fast.projections == stepper.projections == 6
    assert slow.projections == 21


def test_changing_one_token_invalidates_everything_after_it():
    old = ["the", "cat", "sat", "on", "the", "mat"]
    new = ["the", "dog", "sat", "on", "the", "mat"]

    assert reusable_prefix_length(old, new) == 1
    assert reusable_prefix_length(old, old) == 6
    assert reusable_prefix_length(old, ["the", "cat"]) == 2
    assert reusable_prefix_length(old, ["a", "cat"]) == 0

    model = build_model()
    cache = KVCache()
    first = decode_with_cache(model, old, cache)

    model.projections = 0
    tail, kept = extend_cached(model, cache, old, new)
    assert kept == 1
    # Positions 1..5 all had to be recomputed, even though 4 of the 5 tokens
    # are the same words as before.
    assert model.projections == 5
    assert len(cache.keys) == len(cache.values) == len(new)

    combined = first[:kept] + tail
    expected = decode_without_cache(build_model(), new)
    for i, (a, b) in enumerate(zip(expected, combined, strict=True)):
        assert close(a, b), f"position {i} differs"

    # Before the change: untouched. From the change to the end: every output
    # moved, because each later token attended to the changed key and value.
    assert close(first[0], combined[0])
    for i in range(kept, len(new)):
        assert not close(first[i], combined[i]), f"position {i} did not change"

    # Changing only the last token keeps everything before it.
    last = old[:-1] + ["dog"]
    cache2 = KVCache()
    decode_with_cache(model, old, cache2)
    model.projections = 0
    _, kept2 = extend_cached(model, cache2, old, last)
    assert kept2 == 5 and model.projections == 1


def test_cache_must_actually_hold_the_prefix_it_claims_to_reuse():
    # No new tokens: attention will never run, so it cannot catch this for us.
    cache = KVCache()
    with pytest.raises(ValueError):
        extend_cached(build_model(), cache, ["the"], ["the"])

    decode_with_cache(build_model(), ["the"], cache)
    cache.values.clear()
    with pytest.raises(ValueError):
        extend_cached(build_model(), cache, ["the"], ["the"])


def test_broken_invalidation_is_silent_and_wrong():
    old = ["the", "cat", "sat", "on", "the", "mat"]
    new = ["the", "dog", "sat", "on", "the", "mat"]
    expected = decode_without_cache(build_model(), new)

    # Skipping truncation leaves aligned keys and values but the wrong
    # history. A length check alone cannot fix this case.
    stale = KVCache()
    decode_with_cache(build_model(), old, stale)
    wrong = decode_with_cache(build_model(), new[1:], stale)
    assert len(stale) == 11
    assert not close(wrong[-1], expected[-1])

    good = KVCache()
    decode_with_cache(build_model(), old, good)
    right, _ = extend_cached(build_model(), good, old, new)
    assert close(right[-1], expected[-1])


def test_softmax_is_stable_for_huge_scores():
    # exp(1000) overflows a float. Equal scores must still give 0.5 each.
    assert softmax([1000.0, 1000.0]) == [0.5, 0.5]
    # Shift invariance: softmax([1001, 1000]) = softmax([1, 0]) = [e/(e+1), 1/(e+1)]
    # = [0.7310586, 0.2689414] (hand value, 7 digits).
    got = softmax([1001.0, 1000.0])
    assert abs(got[0] - 0.7310586) < 1e-6
    assert abs(got[1] - 0.2689414) < 1e-6


def test_weighted_sum_hand_value():
    # 0.25 * [4, 8] + 0.75 * [0, 4] = [1, 2] + [0, 3] = [1, 5]
    assert weighted_sum([0.25, 0.75], [[4.0, 8.0], [0.0, 4.0]]) == [1.0, 5.0]
    # Truncating keys but keeping stale values must not produce a score.
    with pytest.raises(ValueError):
        weighted_sum([1.0], [[4.0, 8.0], [0.0, 4.0]])
    with pytest.raises(ValueError):
        weighted_sum([1.0], [])
    with pytest.raises(ValueError):
        weighted_sum([0.25, 0.75], [[4.0], [0.0, 4.0]])


def test_attend_scales_scores_by_sqrt_of_dimension():
    # A feature in the fourth column gives raw scores 2 and 0. The value
    # width is one, the key count is two and the query width is four.
    model = TinyAttention({}, None, None, None)
    out = model.attend([0, 0, 0, 1], [[0, 0, 0, 2], [0, 0, 0, 0]], [[3], [-1]])
    assert close(out, [(3 * math.e - 1) / (math.e + 1)])


def test_attend_scale_uses_the_query_width_not_the_number_of_keys():
    model = TinyAttention({}, None, None, None)
    # Appending a second zero-score key changes only the denominator.
    score = math.exp(math.sqrt(2.0))
    for zeros in (1, 2):
        keys = [[2, 0]] + [[0, 0]] * zeros
        values = [[1, 0]] + [[0, 1]] * zeros
        out = model.attend([1, 1], keys, values)
        assert close(out, [score / (score + zeros), zeros / (score + zeros)])


def test_matvec_multiplies_rows_by_the_vector():
    # Not square, so rows and columns cannot be swapped by accident.
    # [1 2 3] . [1 2 3] = 1 + 4 + 9 = 14;  [4 5 6] . [1 2 3] = 4 + 10 + 18 = 32
    assert matvec([[1, 2, 3], [4, 5, 6]], [1, 2, 3]) == [14, 32]
    with pytest.raises(ValueError):
        matvec([[1, 2]], [1, 2, 3])


def test_project_uses_each_matrix_for_its_own_output():
    # x = [1, 2]. Three different, non-symmetric matrices:
    #   wq = [[1, 2], [0, 1]] -> [1 + 4, 0 + 2] = [5, 2]
    #   wk = [[0, 1], [3, 0]] -> [0 + 2, 3 + 0] = [2, 3]
    #   wv = [[2, 3], [4, 5]] -> [2 + 6, 4 + 10] = [8, 14]
    model = TinyAttention({"a": [1, 2]}, [[1, 2], [0, 1]], [[0, 1], [3, 0]], [[2, 3], [4, 5]])
    query, key, value = model.project("a")
    assert query == [5, 2]
    assert key == [2, 3]
    assert value == [8, 14]

def test_extend_shorten_and_clear_a_single_live_cache():
    model = build_model()
    cache = KVCache()
    previous = []
    for prompt, kept in [(["the", "cat"], 0), (["the", "cat", "sat"], 2),
                         (["the"], 1), (["the"], 1), ([], 0), (["dog"], 0)]:
        model.projections = 0
        tail, reused = extend_cached(model, cache, previous, prompt)
        assert reused == kept
        assert model.projections == len(prompt) - kept
        assert tail == decode_without_cache(build_model(), prompt)[kept:]
        assert len(cache.keys) == len(cache.values) == len(prompt)
        previous = prompt
