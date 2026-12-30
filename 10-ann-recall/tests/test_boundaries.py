import numpy as np
import pytest

from ann.search import HyperplaneLSH, recall_at_k, top_k_exact, top_k_naive


def test_cutoff_ties_across_blocks():
    docs = np.array([[0., 1.]] + [[1., 0.]] * 7)
    queries = np.array([[1., 0.], [0., 1.], [-1., 0.]])
    orders = [[1, 2, 3, 4, 5, 6, 7, 0], list(range(8)), list(range(8))]
    for k in [6, 1, 4, 0, 8, 10]:
        expected = [order[:k] for order in orders]
        assert [top_k_naive(docs, q, k) for q in queries] == expected
        assert top_k_exact(docs, queries, k, block=2).tolist() == expected

    # A tie *inside* the top three, with a strictly lower excluded score.
    # This also checks ranking when there is no tie at the cutoff.
    docs = np.array([[0., 1.], [1., 0.], [1., 0.], [-1., 0.]])
    assert top_k_exact(docs, queries[:1], 3).tolist() == [[1, 2, 0]]


def test_replacement_does_not_keep_old_buckets():
    # Keep the two corpora the same size: stale IDs remain valid indices,
    # so an implementation that just appends buckets fails by returning hits.
    index = HyperplaneLSH(2, 1, 2)
    index.planes = np.eye(2)
    index.add(np.array([[1., 1.], [-1., -1.]]))
    assert index.search(np.array([1., 1.]), 3) == ([0], 1)
    index.add(np.array([[1., -1.], [1., -1.]]))
    assert index.search(np.array([1., 1.]), 3) == ([], 0)
    assert index.search(np.array([1., -1.]), 3) == ([0, 1], 2)


@pytest.mark.parametrize("width", [64, 65, 129])
def test_highest_hash_bit_separates_candidates(width):
    # The last plane is the only one that distinguishes these two vectors.
    index = HyperplaneLSH(2, 1, width)
    index.planes = np.array([[1., 0.]] * (width - 1) + [[0., 1.]])
    corpus = np.array([[1., -1.], [1., 1.]])
    assert index.keys(corpus).tolist() == [[(1 << (width - 1)) - 1, (1 << width) - 1]]
    index.add(corpus)
    assert index.search(corpus[1], 2) == ([1], 1)


def test_hash_seed_controls_reproducible_partitions():
    probes = np.eye(8)
    original = HyperplaneLSH(8, 3, 5, seed=8).keys(probes)
    assert np.array_equal(original, HyperplaneLSH(8, 3, 5, seed=8).keys(probes))
    assert not np.array_equal(original, HyperplaneLSH(8, 3, 5, seed=9).keys(probes))


def test_naive_and_block_search_both_reject_mismatched_dimensions():
    docs = np.eye(3)
    with pytest.raises(ValueError):
        top_k_naive(docs, [1., 2.], 1)
    with pytest.raises(ValueError):
        top_k_exact(docs, np.ones((1, 2)), 1)


def test_recall_must_not_silently_drop_a_missing_query():
    with pytest.raises(ValueError):
        recall_at_k([[1]], [[1], [2]], 1)


def test_recall_requires_a_well_defined_denominator():
    for truth, k in [([], 1), ([[1]], 0), ([[1]], -1), ([[1]], 2), ([[1, 1]], 2)]:
        with pytest.raises(ValueError):
            recall_at_k(truth, truth, k)
    # A filtered search can legitimately return fewer than k items.
    assert recall_at_k([[], [3]], [[1, 2], [3, 4]], 2) == 0.25
    # A repeated result is only one hit. Extra reference IDs do not count.
    assert recall_at_k([[2, 2]], [[2, 3, 4]], 2) == 0.5
    assert recall_at_k([[4, 5]], [[2, 3, 4]], 2) == 0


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
    row = data["sets"]["real"][0]
    assert row["median_vectors_scored"] == 1.5
    assert row["mean_share_of_corpus_scored"] == 0.5
