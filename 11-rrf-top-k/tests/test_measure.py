import numpy as np
import pytest
from measure import paired_interval, summarize, validate


def test_seeded_intervals_match_direct_sampling_of_whole_questions():
    # Direct sampling keeps both outcomes of a question together. The
    # experiment uses frequency matrices instead. With 401 draws, the
    # central 95% endpoints are ordered means 11 and 391 (one-based).
    rows = [[1, 0.25], [-1, 0], [0, -1], [0, 0.75], [0, 0.5], [1, 1], [1, -0.5]]
    rng = np.random.Generator(np.random.PCG64(20261226))
    draws = rng.choice(rows, size=(401, len(rows)), axis=0)
    means = np.sort(draws.mean(axis=1), axis=0)
    expected = means[[10, 390]].T.round(8).tolist()
    assert paired_interval(rows, samples=401) == expected
    assert paired_interval([-1, 0, 1], samples=2000) == [-1.0, 1.0]


def test_duplicate_question_rows_rejected_but_multiple_labels_are_fine():
    row = {
        "qid": 81,
        "group": "fiqa",
        "bm": [3, 10],
        "emb": list(range(100)),
        "gold": [1, 90],
    }
    validate([row], "fiqa", 1)
    with pytest.raises(ValueError):
        validate([row, row], "fiqa", 2)
    with pytest.raises(ValueError):
        validate([dict(row, emb=[1] * 100)], "fiqa", 1)


def test_five_slots_and_multiple_labels():
    emb = list(range(1, 101))
    bm = list(range(2, 102))
    records = [
        {"qid": q, "group": "fiqa", "bm": bm, "emb": emb, "gold": g}
        for q, g in [(4, [1]), (8, [1, 2]), (22, [11]), (41, [1000])]
    ]
    stats, examples, _ = summarize(records, samples=250)
    assert stats["metrics"]["pin5"]["hits"] == 2
    assert stats["metrics"]["rrf60"]["hits"] == 2
    assert stats["comparisons"]["pin5-rrf60"]["gains"] == 1
    assert stats["comparisons"]["pin5-rrf60"]["losses"] == 1
    assert stats["first"]["dropped"] == 2 and stats["first"]["lost_hit"] == 1
    assert examples["gain"]["qid"] == 4 and examples["loss"]["qid"] == 22
    assert stats["metrics"]["pin5"]["recall"] == 0.5
