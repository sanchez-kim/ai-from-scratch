from backprop.value import Value


def test_constant_zero_power_at_zero_does_not_change_accumulated_gradient():
    x = Value(0.0)
    y = x ** 0 + x * 3
    assert y.data == 1.0
    y.backward()
    assert x.grad == 3.0
