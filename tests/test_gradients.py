"""Compare every analytic backward pass with a numerical gradient.

Each layer is wrapped in a scalar function ``L = sum(layer(x) * g)`` with a
fixed random ``g``. Then ``dL/dx`` equals ``layer.backward(g)``, so one
check covers the full vector-Jacobian product.
"""

import numpy as np
import pytest

from mnist.numpy_nn import CrossEntropyLoss, Dense, ReLU, Softmax, mlp
from tests.gradcheck import numerical_grad, relative_error

TOL = 1e-6


@pytest.fixture
def rng():
    return np.random.default_rng(42)


def _check_input_grad(layer, x, rng):
    g = rng.normal(size=layer(x).shape)

    def f():
        return float((layer(x) * g).sum())

    layer(x)
    analytic = layer.backward(g)
    numeric = numerical_grad(f, x)
    assert relative_error(analytic, numeric) < TOL


def test_dense_input_grad(rng):
    _check_input_grad(Dense(7, 5, rng), rng.normal(size=(4, 7)), rng)


@pytest.mark.parametrize("name", ["W", "b"])
def test_dense_param_grads(rng, name):
    layer = Dense(6, 4, rng)
    x = rng.normal(size=(5, 6))
    g = rng.normal(size=(5, 4))

    def f():
        return float((layer(x) * g).sum())

    layer(x)
    layer.backward(g)
    analytic = layer.grads()[name].copy()
    numeric = numerical_grad(f, layer.params()[name])
    assert relative_error(analytic, numeric) < TOL


def test_relu_input_grad(rng):
    # Keep inputs away from 0, where ReLU has no derivative.
    x = rng.normal(size=(4, 9))
    x += np.sign(x) * 0.1
    _check_input_grad(ReLU(), x, rng)


def test_softmax_input_grad(rng):
    _check_input_grad(Softmax(), rng.normal(size=(3, 10)) * 3, rng)


def test_cross_entropy_logit_grad(rng):
    loss = CrossEntropyLoss()
    logits = rng.normal(size=(6, 10)) * 2
    y = rng.integers(0, 10, 6)

    loss(logits, y)
    analytic = loss.backward()
    numeric = numerical_grad(lambda: loss(logits, y), logits)
    assert relative_error(analytic, numeric) < TOL


def test_softmax_layer_matches_fused_loss(rng):
    """Softmax layer followed by -log p_y gives the same gradient as the fused loss."""
    logits = rng.normal(size=(5, 10))
    y = rng.integers(0, 10, 5)
    n = len(y)

    softmax = Softmax()
    p = softmax(logits)
    grad_p = np.zeros_like(p)
    grad_p[np.arange(n), y] = -1.0 / (n * p[np.arange(n), y])
    via_layer = softmax.backward(grad_p)

    loss = CrossEntropyLoss()
    loss(logits, y)
    np.testing.assert_allclose(via_layer, loss.backward(), atol=1e-12)


def test_full_mlp_param_grads(rng):
    """Backprop through Dense -> ReLU -> Dense -> ReLU -> Dense -> loss."""
    model = mlp([8, 6, 5, 3], rng)
    loss = CrossEntropyLoss()
    x = rng.normal(size=(10, 8))
    y = rng.integers(0, 3, 10)

    def f():
        return loss(model(x), y)

    f()
    model.backward(loss.backward())
    analytic = {
        (i, k): g.copy() for i, layer in enumerate(model.layers) for k, g in layer.grads().items()
    }
    for (i, k), grad in analytic.items():
        numeric = numerical_grad(f, model.layers[i].params()[k])
        assert relative_error(grad, numeric) < TOL, f"layer {i} param {k}"


def test_full_mlp_input_grad(rng):
    model = mlp([8, 6, 3], rng)
    loss = CrossEntropyLoss()
    x = rng.normal(size=(4, 8))
    y = rng.integers(0, 3, 4)

    def f():
        return loss(model(x), y)

    f()
    analytic = model.backward(loss.backward())
    assert relative_error(analytic, numerical_grad(f, x)) < TOL


def test_gradcheck_catches_a_wrong_gradient(rng):
    """Sanity check of the checker itself: a broken backward must fail."""

    class BrokenReLU(ReLU):
        def backward(self, grad_out):
            return super().backward(grad_out) * 1.01

    x = rng.normal(size=(3, 5)) + 0.5
    with pytest.raises(AssertionError):
        _check_input_grad(BrokenReLU(), x, rng)
