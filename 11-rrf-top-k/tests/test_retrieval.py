import numpy as np
import pytest
from corpus import digest
from retrieve import Tokenized, checked_array, rank_lists, replay_match


class BM:
    def search(self, words, depth):
        assert words == ["one", "two"]
        return [(2, 4.0), (1, 1.0)]


def test_token_stream_can_be_read_twice_by_part9():
    rows = [(3, "a b"), (10, ""), (11, "c")]
    calls = []

    def split(text):
        calls.append(text)
        return text.split()

    docs = Tokenized(rows, split)
    assert len(docs) == 3 and not calls
    stream = iter(docs)
    assert next(stream) == ["a", "b"] and calls == ["a b"]
    assert list(map(len, stream)) == [0, 1]
    assert list(docs) == [["a", "b"], [], ["c"]]


def test_rank_document_ids_with_short_lexical_list_and_ties():
    x = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    bm, emb = rank_lists(
        "one two", [2, 13, 18], BM(), str.split, x, np.array([1.0, 0.0])
    )
    assert emb == [2, 13, 18] and bm == [18, 13]


def test_do_not_reuse_vectors_after_mutation(tmp_path):
    path = tmp_path / "vectors.npy"
    arr = np.eye(2, 384, dtype=np.float32)
    np.save(path, arr)
    sha = digest(path)
    assert np.array_equal(checked_array(path, 2, sha), arr)
    np.save(path, arr[::-1])
    with pytest.raises(ValueError):
        checked_array(path, 2, sha)


def test_original_rank_checks_fail_on_changed_order():
    record = {"qid": "p010", "group": "paraphrase", "gold": [8], "bm": [9], "emb": [8]}
    old = {
        "query_id": "p010",
        "kind": "paraphrase",
        "gold": 8,
        "rank_top10": {"bm25": None, "embedding": 1, "rrf60": 1, "rrf1": 1},
        "rank_top100": {"bm25": None, "embedding": 1},
    }
    replay_match(record, old)
    with pytest.raises(ValueError):
        replay_match(dict(record, qid="p011"), old)
    with pytest.raises(ValueError):
        replay_match(dict(record, bm=[8]), old)
