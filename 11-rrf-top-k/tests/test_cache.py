import json
import sys
from types import SimpleNamespace

import numpy as np
import prepare
import pytest
from prepare import encode_chunks


def test_resume_validates_inputs_and_outputs(tmp_path):
    calls = []

    def fake(texts, is_query):
        calls.append((list(texts), is_query))
        return np.eye(len(texts), 384, dtype="float32")

    args = (tmp_path, "docs", ["a", "b", "c"], fake)
    first = encode_chunks(*args, size=2)
    second = encode_chunks(*args, size=2)
    assert calls == [(["a", "b"], False), (["c"], False)]
    assert np.array_equal(first, second)
    encode_chunks(tmp_path, "queries", ["abc"], fake)
    assert calls[-1] == (["abc"], True)
    with pytest.raises(ValueError):
        encode_chunks(tmp_path, "docs", ["b", "a", "c"], fake, size=2)
    with pytest.raises(ValueError):
        encode_chunks(*args, size=2, backend={"revision": "other"})
    # Keep the shape, dtype and unit lengths valid so only a content
    # check can detect that the cached embedding has been replaced.
    path = next(tmp_path.glob("docs*.npy"))
    vectors = np.load(path, allow_pickle=False)
    vectors[0] *= -1
    np.save(path, vectors, allow_pickle=False)
    with pytest.raises(ValueError):
        encode_chunks(*args, size=2)


def test_completed_cache_keeps_the_encoder_limit_in_a_fresh_process(
    tmp_path, monkeypatch
):
    # The second run starts with no model and no manifest. Only the shards survive.
    (tmp_path / "hybrid").mkdir()
    (tmp_path / "hybrid/embed.py").write_text("# fixture backend")
    for name in ("PART9", "DATA", "OUT"):
        monkeypatch.setattr(prepare, name, tmp_path)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(prepare, "fiqa", lambda: ([(4, "one")], [(9, "question", [4])]))
    monkeypatch.setattr(prepare, "version", lambda name: "test")
    backend = SimpleNamespace(
        MODEL="BAAI/bge-small-en-v1.5",
        REVISION=prepare.REVISION,
        QUERY_PREFIX="query: ",
        _model=None,
    )
    calls = []

    def encode(texts, is_query):
        calls.append(is_query)
        backend._model = SimpleNamespace(max_seq_length=73)
        return np.eye(len(texts), 384, dtype=np.float32)

    def tokenizer(model, **kwargs):
        assert (model, kwargs["revision"]) == (backend.MODEL, backend.REVISION)
        assert kwargs["local_files_only"] and not kwargs["trust_remote_code"]
        return SimpleNamespace(model_max_length=73)

    backend.embed = encode
    monkeypatch.setitem(sys.modules, "hybrid", SimpleNamespace(embed=backend))
    factory = SimpleNamespace(from_pretrained=tokenizer)
    monkeypatch.setitem(
        sys.modules, "transformers", SimpleNamespace(AutoTokenizer=factory)
    )
    manifest = tmp_path / "fiqa-embeddings.json"
    prepare.main()
    first = json.loads(manifest.read_text())
    assert first.get("max_tokens") == 73
    backend._model = None
    manifest.unlink()
    prepare.main()
    resumed = json.loads(manifest.read_text())
    assert resumed.get("max_tokens") == 73
    assert resumed["arrays"] == first["arrays"]
    assert calls == [True, False]

    backend._model = SimpleNamespace(max_seq_length=72)
    with pytest.raises(ValueError):
        prepare.main()
    assert json.loads(manifest.read_text()) == resumed
