import copy
import math
import random

import pytest

from measure_overflow import naive_numpy
from mlp.core import cross_entropy, init_params, train_step


@pytest.mark.parametrize("offset", [1e16, -1e16])
def test_large_common_shift(offset):
    loss, p = cross_entropy([offset, offset], 0)
    assert loss == pytest.approx(math.log(2))
    assert p == pytest.approx([0.5, 0.5])
    loss, p = cross_entropy([offset, offset + 2], 0)
    assert loss == pytest.approx(math.log1p(math.exp(2)))
    assert sum(p) == pytest.approx(1.0)


def test_negative_target_does_not_select_the_last_logit():
    for stable in (True, False):
        with pytest.raises(ValueError):
            cross_entropy([1., -1.], target=-1, stable=stable)


@pytest.mark.parametrize("context,target,loss", [
    ((0, 1), 1, cross_entropy),
    ((0, 1, 0, 1), 1, cross_entropy),
    ((0, -1, 1), 1, cross_entropy),
    # The NumPy loss accepts -1. The gradient must still reject that label.
    ((0, 0, 0), -1, naive_numpy),
])
def test_invalid_example_cannot_update_the_model(context, target, loss):
    weights = init_params(vocab=2, emb=2, block=3, hidden=4, scale="fan_in", rng=random.Random(120))
    before = copy.deepcopy(weights)
    # A negative target can select the final logit in the loss while
    # matching no class in the gradient. Reject the whole batch.
    with pytest.raises(ValueError):
        train_step(weights, [((0, 0, 1), 0), (context, target)], lr=0.1, loss_fn=loss)
    assert weights == before
