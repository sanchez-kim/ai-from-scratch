import math

import pytest

from mlp.core import cross_entropy


@pytest.mark.parametrize("offset", [1e16, -1e16])
def test_large_common_shift(offset):
    loss, p = cross_entropy([offset, offset], 0)
    assert loss == pytest.approx(math.log(2))
    assert p == pytest.approx([0.5, 0.5])
    loss, p = cross_entropy([offset, offset + 2], 0)
    assert loss == pytest.approx(math.log1p(math.exp(2)))
    assert sum(p) == pytest.approx(1.0)
