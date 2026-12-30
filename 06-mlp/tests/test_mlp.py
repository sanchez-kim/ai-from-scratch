import math
import random
import sys

import numpy as np
import pytest

from mlp import (backward, cross_entropy, forward, init_params, log_sum_exp,
                 make_examples, train_step, zeros_like)


def test_examples_from_one_name():
    examples, itos = make_examples(["emma"], block=3)
    words = [("".join(itos[i] for i in ctx), itos[t]) for ctx, t in examples]
    assert words == [("...", "e"), ("..e", "m"), (".em", "m"), ("emm", "a"), ("mma", ".")]


def test_random_guess_loss_is_ln_vocab():
    # Equal logits mean equal probabilities: the loss of a uniform guess.
    loss, probs = cross_entropy([0.0] * 27, target=5)
    assert loss == pytest.approx(math.log(27), abs=1e-12)
    assert probs == pytest.approx([1 / 27] * 27, abs=1e-12)


def test_stable_equals_naive_on_small_logits():
    rng = random.Random(0)
    for _ in range(200):
        z = [rng.uniform(-10, 10) for _ in range(27)]
        t = rng.randrange(27)
        a, pa = cross_entropy(z, t, stable=True)
        b, pb = cross_entropy(z, t, stable=False)
        ref = np.exp(z)
        ref /= ref.sum()
        for loss, probs in [(a, pa), (b, pb)]:
            assert loss == pytest.approx(-math.log(ref[t]), rel=1e-12, abs=1e-12)
            np.testing.assert_allclose(probs, ref, rtol=1e-12, atol=1e-14)


def test_naive_breaks_where_stable_stays_finite():
    limit = math.log(sys.float_info.max)  # about 709.78
    # Two nearby, overflowing logits give a nonzero loss that can be
    # checked tightly. Replacing the answer with zero would be visible.
    z = [limit + 2, limit + 1]
    with pytest.raises(OverflowError):
        cross_entropy(z, 0, stable=False)
    loss, probs = cross_entropy(z, 0)
    assert loss == pytest.approx(math.log1p(math.exp(-1)), abs=1e-12)
    assert probs == pytest.approx([math.e / (math.e + 1), 1 / (math.e + 1)], abs=1e-12)


def test_train_step_propagates_the_selected_loss_function():
    # measure_overflow alternates stable and naive loss on the same model.
    p = init_params(vocab=2, emb=1, block=1, hidden=1, scale=0.0, rng=random.Random(8))
    p["b2"] = [1000.0, 1000.0]
    batch = [((1,), 0)]
    with pytest.raises(OverflowError):
        train_step(p, batch, lr=0.1, loss_fn=lambda z, t: cross_entropy(z, t, stable=False))
    loss, _ = train_step(p, batch, lr=0.1)
    assert loss == pytest.approx(math.log(2))


def test_naive_breaks_on_underflow_too():
    # exp(-800) is 0.0 in float64, so p[target] is 0 and log(0) fails.
    with pytest.raises(ValueError):
        cross_entropy([-800.0, 0.0], 0, stable=False)
    loss, _ = cross_entropy([-800.0, 0.0], 0)
    assert loss == pytest.approx(800.0)


def test_log_sum_exp_worked_example():
    # log(e^1000 + e^1000) = 1000 + log 2, though e^1000 itself overflows.
    assert log_sum_exp([1000.0, 1000.0]) == pytest.approx(1000.0 + math.log(2), abs=1e-12)
    assert log_sum_exp([1.0, 2.0, 3.0]) == pytest.approx(math.log(sum(math.exp(v) for v in [1, 2, 3])))


def test_gradients_match_finite_differences():
    rng = random.Random(1)
    p = init_params(vocab=5, emb=2, block=2, hidden=4, scale="fan_in", rng=rng)
    batch = [((1, 2), 3), ((0, 4), 0), ((2, 2), 1)]

    def loss(params):
        # An independent matrix implementation also catches matching mistakes
        # in the handwritten forward and backward passes.
        x = np.array([np.asarray(params["C"])[list(ctx)].ravel() for ctx, _ in batch])
        h = np.tanh(x @ params["W1"] + params["b1"])
        z = h @ params["W2"] + params["b2"]
        targets = [t for _, t in batch]
        return np.mean(np.logaddexp.reduce(z, axis=1) - z[np.arange(len(batch)), targets])

    g = zeros_like(p)
    for c, t in batch:
        z, cache = forward(p, c)
        backward(p, cache, cross_entropy(z, t)[1], t, g, 1.0 / len(batch))
    eps = 1e-6
    for name, v in p.items():
        cells = [(r, j) for r in range(len(v)) for j in range(len(v[r]))] if isinstance(v[0], list) \
            else [(None, j) for j in range(len(v))]
        for r, j in cells:
            row, grow = (v[r], g[name][r]) if r is not None else (v, g[name])
            old = row[j]
            row[j] = old + eps
            up = loss(p)
            row[j] = old - eps
            down = loss(p)
            row[j] = old
            expected = (up - down) / (2 * eps)
            assert grow[j] == pytest.approx(expected, abs=1e-8), (name, r, j)


def test_training_lowers_the_loss():
    examples, itos = make_examples(["emma", "olivia", "ava", "isabella", "sophia"])
    p = init_params(len(itos), emb=4, block=3, hidden=16, scale="fan_in", rng=random.Random(0))
    first, _ = train_step(p, examples, lr=0.5)
    for _ in range(50):
        last, _ = train_step(p, examples, lr=0.5)
    assert last < first - 1.0


def test_fan_in_init_uses_the_number_of_inputs():
    # W1 has block*emb = 200 rows (inputs) and 50 columns (hidden units).
    # fan_in std = 1/sqrt(200) = 0.0707; 1/sqrt(50) = 0.141 and 1/200 = 0.005
    # would both miss by far. Std of 10,000 normal draws has a relative
    # standard error of 1/sqrt(2 * 10,000) = 0.7%, so 5% is about 7 sigma.
    p = init_params(vocab=27, emb=200, block=1, hidden=50, scale="fan_in", rng=random.Random(0))
    w1 = np.array(p["W1"])
    assert w1.shape == (200, 50)
    assert np.sqrt((w1 ** 2).mean()) == pytest.approx(1 / math.sqrt(200), rel=0.05)
    # W2 has 50 inputs: std 1/sqrt(50) = 0.141. 1,350 draws, relative
    # standard error 1/sqrt(2 * 1,350) = 1.9%, so 10% is about 5 sigma.
    w2 = np.array(p["W2"])
    assert np.sqrt((w2 ** 2).mean()) == pytest.approx(1 / math.sqrt(50), rel=0.10)


def test_numeric_init_scale_is_the_std():
    # scale=0.5 means std 0.5 for W1 and W2, whatever the layer sizes.
    p = init_params(vocab=27, emb=200, block=1, hidden=50, scale=0.5, rng=random.Random(0))
    assert np.sqrt((np.array(p["W1"]) ** 2).mean()) == pytest.approx(0.5, rel=0.05)
    assert np.sqrt((np.array(p["W2"]) ** 2).mean()) == pytest.approx(0.5, rel=0.10)
    assert p["b1"] == [0.0] * 50 and p["b2"] == [0.0] * 27


def test_one_train_step_by_hand():
    # Hidden outputs are 1/2 and 0. The logits are [-1,-3] and [-2,-2].
    # The largest logit is negative and occurs before the final example.
    a = math.atanh(0.5)
    p = {"C": [[1.0], [0.0]], "W1": [[a]], "b1": [0.0],
         "W2": [[2.0, -2.0]], "b2": [-2.0, -2.0]}
    lr = 0.2
    loss, top = train_step(p, [((0,), 1), ((1,), 0)], lr=lr)
    assert top == pytest.approx(-1.0)
    assert loss == pytest.approx((math.log1p(math.exp(2)) + math.log(2)) / 2)

    # The first example gives class 0 probability q. After averaging the
    # two losses, dL/dz is [q/2, -q/2] and [-1/4, 1/4] respectively.
    q = 1 / (1 + math.exp(-2))
    assert p["W2"][0] == pytest.approx([2 - lr * q / 4, -2 + lr * q / 4])
    delta = lr * (q / 2 - 0.25)
    assert p["b2"] == pytest.approx([-2 - delta, -2 + delta])
    # Back through tanh: (2q)*(1-0.5²) = 1.5q for the first row, -1 for the next.
    assert p["W1"][0] == pytest.approx([a - lr * 1.5 * q])
    assert p["b1"] == pytest.approx([-lr * (1.5 * q - 1)])
    assert [row[0] for row in p["C"]] == pytest.approx([1 - lr * 1.5 * q * a, lr * a])


def test_train_and_validation_names_are_disjoint_with_shared_ids(monkeypatch, tmp_path):
    from mlp import setup

    path = tmp_path / "names.txt"
    path.write_text("amy\nbob\ncai\ndev\n")
    monkeypatch.setattr(setup, "NAMES", path)
    monkeypatch.setattr(setup, "N_TRAIN", 2)
    monkeypatch.setattr(setup, "N_DEV", 2)
    train, dev, letters = setup.load_split()

    def names(rows):
        return "".join(letters[target] for _, target in rows).split(".")[:-1]

    left, right = names(train), names(dev)
    assert len(left) == len(right) == 2
    assert sorted(left + right) == ["amy", "bob", "cai", "dev"]
