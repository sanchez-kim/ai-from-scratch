import numpy as np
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
