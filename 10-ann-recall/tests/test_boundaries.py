import numpy as np
import pytest

from ann.search import HyperplaneLSH, recall_at_k, top_k_exact, top_k_naive


def test_cutoff_ties_across_blocks():
    docs = np.array([[0., 1.]] + [[1., 0.]] * 7)
    queries = np.array([[1., 0.], [0., 1.], [-1., 0.]])
    for k in [6, 1, 4, 0, 8, 10]:
        expected = [top_k_naive(docs, q, k) for q in queries]
        assert top_k_exact(docs, queries, k, block=2).tolist() == expected


def test_replacement_does_not_keep_old_buckets():
    idx = HyperplaneLSH(2, 10, 4, seed=4)
    idx.add(np.array([[1., 0.], [0., 1.]]))
    second = np.array([[0., -1.]])
    idx.add(second)
    fresh = HyperplaneLSH(2, 10, 4, seed=4)
    fresh.add(second)
    for q in np.eye(2):
        assert idx.search(q, 1) == fresh.search(q, 1)


def test_recall_must_not_silently_drop_a_missing_query():
    with pytest.raises(ValueError):
        recall_at_k([[1]], [[1], [2]], 1)


def test_recall_requires_a_well_defined_denominator():
    for truth, k in [([], 1), ([[1]], 0), ([[1]], -1), ([[1]], 2), ([[1, 1]], 2)]:
        with pytest.raises(ValueError):
            recall_at_k(truth, truth, k)
    # A filtered search can legitimately return fewer than k items.
    assert recall_at_k([[], [3]], [[1, 2], [3, 4]], 2) == 0.25


def test_invalid_block_and_k_never_return_uninitialised_ids():
    docs = np.eye(3)
    for size in (0, -1):
        with pytest.raises(ValueError):
            top_k_exact(docs, docs, 1, block=size)
    with pytest.raises(ValueError):
        top_k_naive(docs, docs[0], -1)
    with pytest.raises(ValueError):
        top_k_exact(docs, docs, -1)
    index = HyperplaneLSH(3, 2, 8)
    index.add(docs)
    with pytest.raises(ValueError):
        index.search(-docs[0], -1)


def test_report_preserves_half_integer_median(tmp_path, monkeypatch):
    import json
    import measure_lsh

    (tmp_path / "data").mkdir()
    output = tmp_path / "results"
    output.mkdir()
    profile = {"neighbour_cosine_median_over_queries": {"rank_10": 0.5}}
    (output / "vectors.json").write_text(json.dumps({"datasets": dict(real=profile, random=profile)}))
    # The opposite queries see one and two candidates respectively.
    for name in ["real", "random"]:
        np.savez(tmp_path / "data" / (name + ".npz"),
                 corpus=np.array([[1.], [-1.], [-1.]]),
                 queries=np.array([[1.], [-1.]]), truth=np.array([[0], [1]]))
    monkeypatch.setattr(measure_lsh, "HERE", tmp_path)
    monkeypatch.setattr(measure_lsh, "K", 1)
    monkeypatch.setattr(measure_lsh, "TABLES", [1])
    measure_lsh.main()
    data = json.loads((output / "lsh-sweep.json").read_text())
    assert data["sets"]["real"][0]["median_vectors_scored"] == 1.5
