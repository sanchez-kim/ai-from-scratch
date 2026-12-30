"""Row order is part of the cached embedding format."""

import hashlib
import json

import numpy as np
import pytest

import measure_fusion as fusion
from hybrid import data, embed


@pytest.fixture
def cache(tmp_path, monkeypatch):
    docs = [{"id": "a", "text": "one"}, {"id": "b", "text": "two"}]
    queries = [{"query_id": "q0", "query": "first"}, {"query_id": "q1", "query": "second"}]
    monkeypatch.setattr(data, "PART8", tmp_path)
    for name, rows in [("data/corpus.jsonl", docs), ("results/queries.jsonl", queries)]:
        path = tmp_path / name
        path.parent.mkdir()
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    hashes = data.input_hashes()
    monkeypatch.setattr(fusion, "RESULTS", tmp_path)
    (tmp_path / "ids.json").write_text(json.dumps({"docs": ["a", "b"], "queries": ["q0", "q1"]}))

    files = {}
    for key, values in [("DOC_VECS", [[1, 0], [0, 1]]),
                        ("QUERY_VECS", [[0, 1], [-1, 0]]),
                        ("QUERY_VECS_NOPREFIX", [[0, -1], [1, 0]])]:
        path = tmp_path / (key + ".npy")
        monkeypatch.setattr(fusion, key, path)
        np.save(path, np.array(values, dtype=np.float32))
        files["data/" + path.name] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                                     "shape": [2, 2]}
    manifest = {"files": files, "inputs_sha256": hashes, "model": embed.MODEL,
                "revision": embed.REVISION, "query_prefix": embed.QUERY_PREFIX}
    (tmp_path / "embeddings.json").write_text(json.dumps(manifest))
    return docs, queries, hashes


def test_vectors_stay_attached_to_their_documents_and_queries(cache):
    docs, prefixed, plain = fusion.load_vectors(*cache)
    np.testing.assert_array_equal(prefixed @ docs.T, [[0, 1], [-1, 0]])
    np.testing.assert_array_equal(plain @ docs.T, [[0, -1], [1, 0]])


@pytest.mark.parametrize("change", ["docs", "queries", "corpus", "question", "vectors", "prefix"])
def test_stale_vectors_cannot_be_scored(cache, change):
    docs, queries, hashes = cache
    if change == "docs":
        docs.reverse()
    elif change == "queries":
        queries.reverse()
    elif change in ("corpus", "question"):
        relative = "data/corpus.jsonl" if change == "corpus" else "results/queries.jsonl"
        path = data.PART8 / relative
        path.write_text(path.read_text().replace("one", "new").replace("first", "new"))
        hashes = data.input_hashes()
    elif change == "vectors":
        # Both rows are still unit vectors. Only the digest can catch this swap.
        np.save(fusion.QUERY_VECS, np.load(fusion.QUERY_VECS)[::-1])
    elif change == "prefix":
        path = fusion.RESULTS / "embeddings.json"
        manifest = json.loads(path.read_text())
        manifest["query_prefix"] = "Old instruction: "
        path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="embed_corpus"):
        fusion.load_vectors(docs, queries, hashes)


def test_original_cache_needs_the_original_input_hashes(cache):
    docs, queries, hashes = cache
    path = fusion.RESULTS / "embeddings.json"
    manifest = json.loads(path.read_text())
    archived = {"inputs_sha256": manifest.pop("inputs_sha256")}
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="embed_corpus"):
        fusion.load_vectors(*cache)
    (fusion.RESULTS / "fusion.json").write_text(json.dumps(archived))
    _, prefixed, _ = fusion.load_vectors(*cache)
    np.testing.assert_array_equal(prefixed, [[0, 1], [-1, 0]])
    with pytest.raises(ValueError, match="embed_corpus"):
        fusion.load_vectors(docs, queries, {**hashes, "08-bm25/data/corpus.jsonl": "new"})


@pytest.mark.parametrize("values", [
    [[0., 2.], [-1., 0.]],  # dot products are no longer cosine scores
    [[1., 0.]],            # missing a query
    [[1.], [-1.]],         # different feature space
    [[0., 1.], [np.nan, 1.]],
], ids=["scaled", "missing-row", "wrong-width", "non-finite"])
def test_invalid_model_output_is_rejected_even_with_a_matching_digest(cache, values):
    path = fusion.QUERY_VECS
    np.save(path, values)
    record = fusion.RESULTS / "embeddings.json"
    manifest = json.loads(record.read_text())
    manifest["files"]["data/" + path.name] = {
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "shape": list(np.shape(values))
    }
    record.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="embed_corpus"):
        fusion.load_vectors(*cache)
