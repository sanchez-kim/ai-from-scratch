"""Part 8 covers BM25 scoring. Here the contract is how it enters fusion."""

import json

from common import top_k
from hybrid import data, rrf
from hybrid.bm25 import BM25, tokenize


def test_lexical_and_embedding_rankings_use_the_same_document_ids(tmp_path, monkeypatch):
    # The embedding scores tie on docs 0 and 1. The only matching token
    # is in the title of doc 1, with different case from the query.
    docs = [{"id": "x", "title": "Red", "text": "first"},
            {"id": "y", "title": "Bm25", "text": "second"},
            {"id": "z", "title": "Gold", "text": "third"}]
    queries = [{"kind": "paraphrase", "query": "absent", "gold_id": "x"},
               {"kind": "lexical", "query": "BM25", "gold_id": "y"}]
    for name, rows in [("data/corpus.jsonl", docs), ("results/queries.jsonl", queries)]:
        path = tmp_path / name
        path.parent.mkdir()
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    monkeypatch.setattr(data, "PART8", tmp_path)

    corpus = data.load_corpus()
    index = BM25([tokenize(data.searchable_text(d)) for d in corpus])
    dense = top_k([0.8, 0.8, 0.1], k=2)
    assert dense == [0, 1]
    for kind in ("lexical", "paraphrase"):
        question, = data.load_queries(kind)
        sparse = [i for i, _ in index.search(tokenize(question["query"]))]
        assert sparse == ([1] if kind == "lexical" else [])
        best = rrf([sparse, dense])[0][0]
        assert corpus[best]["id"] == question["gold_id"]
