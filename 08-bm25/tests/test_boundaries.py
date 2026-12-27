from bm25.bm25 import BM25


def test_search_empty_corpus():
    assert BM25([]).search(["missing"]) == []
    assert BM25([[], []]).search(["missing"]) == []
