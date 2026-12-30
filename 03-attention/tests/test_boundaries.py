import pytest

from attention.core import attention, split_heads


@pytest.mark.parametrize("matrix,heads", [
    ([], 1), ([[]], 1), ([[1, 2, 3, 4, 5]], 2), ([[1, 2], [3]], 2), ([[1]], 0),
])
def test_split_heads_rejects_invalid_geometry(matrix, heads):
    with pytest.raises(ValueError):
        split_heads(matrix, heads)


@pytest.mark.parametrize("q,k,v", [
    ([[1., 2.]], [[1.], [3.]], [[1.], [6.]]),       # Q and K must share a width
    ([[1.]], [[1., 9.], [2.]], [[1.], [5.]]),       # ragged K
    ([[1.]], [[1.], [2.]], []),                     # no values
    ([[1.]], [[1.], [2.]], [[9.], [0., 4.]]),       # ragged V
])
def test_attention_cannot_drop_coordinates_or_tokens(q, k, v):
    with pytest.raises(ValueError):
        attention(q, k, v)
