import pytest
from page_check import inspect_pages, page_map


def test_uses_stable_page_id_without_merging_titles():
    docs = [
        {"id": "8-p0", "title": "x", "url": "a"},
        {"id": "8-p1", "title": "x", "url": "a"},
        {"id": "89-p0", "title": "x", "url": "b"},
    ]
    assert page_map(docs) == [8, 8, 89]
    docs[-1]["url"] = "a"
    with pytest.raises(ValueError):
        page_map(docs)


def test_same_page_remains_while_exact_source_falls_out():
    row = {
        "qid": "p001",
        "group": "paraphrase",
        "emb": list(range(100)),
        "bm": list(range(1, 101)),
        "gold": [0],
    }
    summary = inspect_pages([row], [7, 7] + list(range(8, 107)))
    assert summary["methods"]["rrf60"] == {"exact": 0, "same_page": 1, "page_only": 1}
    assert summary["rank_one_drops"] == {"total": 1, "page_still_present": 1}
    assert summary["vs_rrf"]["gains"] == 0
