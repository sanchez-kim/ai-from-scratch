import math
import random
from fractions import Fraction

import pytest
from rules import compare, measure, pin_five, rankings, rrf, trace_first


def test_both_votes_can_beat_first_and_ties_use_numeric_id():
    assert rrf([10, 5], [2, 5]) == [5, 2, 10]
    # Two rank-62 votes tie one rank-1 vote at k=60.
    first = list(range(100, 161)) + [7]
    other = list(range(300, 361)) + [7]
    assert rrf(first, other)[:3] == [7, 100, 300]


def test_one_list_and_zero_shared():
    assert rrf([], [3, 1]) == [3, 1]
    assert rrf([3, 1], []) == [3, 1]
    with pytest.raises(ValueError):
        rrf([2, 2], [5])


def test_keep_five_in_order_deduplicate_preserve_remaining_rrf_order():
    assert pin_five(
        [4, 3, 2, 1, 0, 10, 9, 8, 7, 6], [7, 4, 6, 5, 2, 3, 8, 9, 10, 0, 1]
    ) == [4, 3, 2, 1, 0, 7, 6, 5, 8, 9]


def test_qrels_post_ranking_one_of_two():
    m = measure([4, 7, 1], [7, 9])
    assert m["hit"] == 1 and m["rr"] == 0.5 and m["recall"] == 0.5
    assert m["ndcg"] == pytest.approx((1 / math.log2(3)) / (1 + 1 / math.log2(3)))
    perfect = measure(list(range(10)), list(range(12)))
    assert perfect["rr"] == 1
    assert perfect["ndcg"] == pytest.approx(1) and perfect["recall"] == pytest.approx(
        10 / 12
    )


def test_cutoff_and_invalid_inputs():
    assert set(measure(list(range(11)), [10]).values()) == {0}
    for output, gold in [([2, 2], [2]), ([2], []), ([2], [1, 1])]:
        with pytest.raises(ValueError):
            measure(output, gold)


def test_multi_hit_same_query_loses_first_doc_but_keeps_a_hit():
    emb = list(range(1, 101))
    bm = list(range(2, 102))
    runs = rankings(bm, emb)
    assert 1 not in runs["rrf60"][:10] and 2 in runs["rrf60"][:10]
    # 61 challengers win. The last winner has ranks 61 and 62.
    assert trace_first(bm, emb, [1, 2]) == {
        "doc": 1,
        "rrf_rank": 62,
        "bm_rank": None,
        "both_in_ten": 10,
        "lost_hit": False,
    }
    assert trace_first(bm, emb, [1])["lost_hit"] is True
    assert trace_first(bm, emb, [2]) is None


def test_distinguishes_the_direction_of_each_change():
    # Every transition has a different frequency. Swapping before and
    # after must change gains and losses, even when total queries agree.
    before = [1, 1, 1, 0, 0, 0, 0, 0, 0, 0]
    after = [1, 1, 0, 1, 1, 1, 0, 0, 0, 0]
    assert compare(before, after) == {
        "kept": 2,
        "losses": 1,
        "gains": 3,
        "neither": 4,
    }
    with pytest.raises(ValueError):
        compare([1, 0], [0])


def test_random_rankings_match_exact_fraction_oracle_for_short_lists():
    rng = random.Random(31)
    for _ in range(100):
        a, b = [rng.sample(range(35), 10) for _ in range(2)]

        def exact(d, lists=(a, b)):
            return sum(
                (Fraction(1, 61 + x.index(d)) for x in lists if d in x), Fraction()
            )

        expected = sorted(set(a + b), key=lambda d: (-exact(d), d))
        assert rrf(a, b) == expected
        runs = rankings(a, b)
        keep = runs["pin5"]
        assert keep[:5] == b[:5] and len(set(keep)) == len(keep) == 10
        assert keep[5:] == [d for d in expected if d not in b[:5]][:5]


def test_rank_one_beats_two_votes_only_for_small_k():
    # 8번은 3위와 4위다. k=1에서는 1/4 + 1/5 < 1/2지만 k=2부터 역전된다.
    runs = rankings([1, 3, 8], [2, 4, 5, 8])
    assert runs["rrf1"][:3] == [1, 2, 8]
    assert runs["rrf60"][:3] == [8, 1, 2]


def test_k1_third_and_second_are_level_with_first_and_eleventh():
    # p330, reduced to the two candidates and the slots ahead of them.
    # Doc 2903 gets 1/4 + 1/3. Doc 8532 gets 1/2 + 1/12. Both equal 7/12.
    bm = [8532, 4209, 2903]
    embedding = [8313, 2903, 8240, 520, 5297, 4390, 9372, 8374, 2719, 9904, 8532]
    assert rankings(bm, embedding)["rrf1"][:2] == [2903, 8532]


def test_exact_tie_at_tenth_keeps_smaller_numeric_id():
    # Nine documents are ahead. IDs 2 and 10 both earn 5/198 at k=60.
    # 1/72 + 1/88 equals 1/66 + 1/99. Binary rounding would drop ID 2.
    bm = [101, 102, 103, 104, 105, 10, 106, 107, 108, 109, 200, 2]
    embedding = list(range(101, 110)) + list(range(201, 219)) + [2]
    embedding += list(range(301, 311)) + [10]
    assert rrf(bm, embedding)[9:11] == [2, 10]
