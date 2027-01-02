import pytest
from audit import audit_one, audit_rows


def test_same_first_five_set_does_not_change_membership():
    result = audit_one(
        {"qid": 1, "bm": list(range(100)), "emb": list(range(100)), "gold": [9]}
    )
    assert result["inserted"] == 0
    assert not result["gain"] and not result["loss"]
    assert result["protected"] == 5


def test_every_loss_has_only_late_rrf_labels_and_every_gain_a_new_prefix_label():
    rows = [
        {"qid": i, "bm": list(range(2, 102)), "emb": list(range(1, 101)), "gold": [g]}
        for i, g in [(1, 1), (2, 11), (3, 2)]
    ]
    a = audit_rows(rows)
    assert a["gains"] == 1 and a["losses"] == 1
    assert a["gained_by_embedding_rank"] == {1: 1}
    assert a["lost_by_rrf_rank"] == {10: 1}
    assert a["slots_replaced"] == 3
    assert a["questions"] == 3


def test_first_place_tie_for_the_last_slot():
    row = {
        "qid": 15,
        "bm": [2] + list(range(3, 12)),
        "emb": [12] + list(range(3, 12)),
        "gold": [12],
    }
    counts = audit_rows([row])
    tie = counts["first_place_ties_at_cutoff"][0]
    assert tie["qid"] == 15 and tie["rank10"] == 2 and tie["rank11"] == 12
    assert tie["score"] == 1 / 61


def test_cross_check_rejects_missing_candidates():
    with pytest.raises(ValueError):
        audit_one({"qid": 1, "bm": [], "emb": [3], "gold": [3]})
