"""Isolated git/AST/stub and stdlib mathematics; never import Torch or Triton."""
import builtins
import math
import pytest

@pytest.fixture(autouse=True)
def no_vendor_import(monkeypatch):
    original = builtins.__import__
    def guard(name, *args, **kwargs):
        if name.split('.')[0] in ('torch', 'triton', 'aiter', 'transformer_engine', 'megatron'):
            pytest.fail('host vendor import')
        return original(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', guard)


def sigmoid(value):
    if value >= 0:
        return 1 / (1 + math.exp(-value))
    e = math.exp(value)
    return e / (1 + e)


@pytest.mark.parametrize('gate', [-1000, -80, -20, -1, 0, 1, 20, 80, 1000])
@pytest.mark.parametrize('x', [-7.5, 0.0, 2.0])
def test_stdlib_FP64_formula_gradients(gate, x):
    # Mathematical identities only: not Triton execution or BF16 cast equivalence.
    dy, epsilon = -0.75, 1e-4
    s = sigmoid(gate)
    dx, dg = dy * s, dy * x * s * (1 - s)
    loss = lambda xx, gg: dy * xx * sigmoid(gg)
    dxf = (loss(x + epsilon, gate) - loss(x - epsilon, gate)) / (2 * epsilon)
    dgf = (loss(x, gate + epsilon) - loss(x, gate - epsilon)) / (2 * epsilon)
    assert all(math.isfinite(v) for v in (s, dx, dg, dxf, dgf))
    assert math.isclose(dx, dxf, rel_tol=1e-8, abs_tol=1e-10)
    assert math.isclose(dg, dgf, rel_tol=1e-7, abs_tol=1e-10)
    if gate == 0:
        assert s == 0.5 and dg == dy * x / 4
