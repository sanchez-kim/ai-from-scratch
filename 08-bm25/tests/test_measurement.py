"""Check the retrieval measurements on a hand-labelled corpus."""

import json

import pytest

from bm25 import BM25, data, tokenize
from common import all_queries, corpus_tokens, dense, top_k
from measure_retrieval import evaluate


def test_query_groups_title_indexing_and_misses(tmp_path, monkeypatch):
    # The first two documents tie on a title-only match. The last query
    # misses entirely and must still count in the denominators.
    documents = [{"id": "a", "title": "Blue", "text": "one"},
                 {"id": "b", "title": "Blue", "text": "two"},
                 {"id": "c", "title": "Red", "text": "two"}]
    queries = [{"kind": "paraphrase", "query": "absent", "gold_id": "c"},
               {"kind": "lexical", "query": "blue", "gold_id": "b"}]
    for name, rows in [("data/corpus.jsonl", documents), ("results/queries.jsonl", queries)]:
        path = tmp_path / name
        path.parent.mkdir()
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    monkeypatch.setattr(data, "ROOT", tmp_path)

    docs, tokens = corpus_tokens()
    index = BM25(tokens)
    questions = all_queries()
    assert [q["kind"] for q in questions] == ["lexical", "paraphrase"]
    ids = [d["id"] for d in docs]
    words = [tokenize(q["query"]) for q in questions]
    gold = [ids.index(q["gold_id"]) for q in questions]
    assert top_k(dense(index.scores(words[0]), len(docs)), k=2) == [0, 1]
    metrics = evaluate(index, words, gold)
    assert metrics["hits"] == [True, False]
    assert metrics["recall@10"] == 0.5
    assert metrics["mrr@10"] == 0.25


def test_cutoff_labels_and_all_miss_report():
    metrics = evaluate(BM25([["x"]]), [["absent"]], [0], k=1)
    assert metrics["recall@1"] == metrics["mrr@1"] == 0
    assert metrics["mean_len_of_top1_docs"] is None
    json.dumps(metrics, allow_nan=False)


@pytest.mark.parametrize("questions,gold,k", [
    ([["x"], ["x"]], [0], 10), ([["x"]], [0, 0], 10), ([], [], 10), ([["x"]], [0], 0),
])
def test_evaluation_rejects_an_undefined_denominator_or_cutoff(questions, gold, k):
    with pytest.raises(ValueError):
        evaluate(BM25([["x"]]), questions, gold, k)
