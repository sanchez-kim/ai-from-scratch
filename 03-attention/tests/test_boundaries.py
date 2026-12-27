import pytest

from attention.core import split_heads


@pytest.mark.parametrize("matrix,heads", [([[1, 2, 3, 4, 5]], 2), ([[1, 2], [3]], 2), ([[1]], 0)])
def test_split_heads_rejects_invalid_geometry(matrix, heads):
    with pytest.raises(ValueError):
        split_heads(matrix, heads)
