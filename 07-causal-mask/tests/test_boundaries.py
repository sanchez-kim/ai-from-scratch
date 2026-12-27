import torch

from charformer.data import batch


def test_exactly_one_valid_window():
    x, y = batch(torch.arange(5), 1, 4, torch.Generator().manual_seed(1))
    assert x.tolist() == [[0, 1, 2, 3]]
    assert y.tolist() == [[1, 2, 3, 4]]


def test_last_legal_window_is_sampled():
    x, y = batch(torch.arange(6), 32, 4, torch.Generator().manual_seed(1))
    assert set(x[:, 0].tolist()) == {0, 1}
    assert set(y[:, -1].tolist()) == {4, 5}
