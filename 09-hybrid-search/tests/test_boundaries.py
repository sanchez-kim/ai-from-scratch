import pytest

from hybrid.bm25 import BM25
from hybrid.fusion import cosine, dot, sum_scores


def test_search_empty_corpus():
    assert BM25([]).search(["missing"]) == []
    assert BM25([[], []]).search(["missing"]) == []


def test_fusion_without_lexical_matches():
    empty = BM25([["x"]]).search(["absent"])
    assert sum_scores([empty, [(0, .7), (1, .5)]]) == [(0, 1.0), (1, 0.0)]
    assert sum_scores([[], []]) == []


@pytest.mark.parametrize("similarity", [dot, cosine])
def test_incompatible_vectors(similarity):
    with pytest.raises(ValueError):
        similarity([1.0, 1.0], [1.0])
