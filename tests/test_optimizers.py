import numpy as np
import pytest

from mnist.numpy_nn import SGD, Adam, CrossEntropyLoss, Dense, mlp


def _toy_problem(seed: int = 0):
    """Three Gaussian blobs in 2D. Linearly separable enough for a small MLP."""
    rng = np.random.default_rng(seed)
    centres = np.array([[0.0, 3.0], [3.0, -2.0], [-3.0, -2.0]])
    y = rng.integers(0, 3, 300)
    x = centres[y] + rng.normal(scale=0.7, size=(300, 2))
    return x, y, rng


def _train(make_opt, steps: int = 200) -> tuple[float, float]:
    x, y, rng = _toy_problem()
    model = mlp([2, 16, 3], rng)
    loss_fn = CrossEntropyLoss()
    opt = make_opt(model.layers)
    first = loss_fn(model(x), y)
    for _ in range(steps):
        loss_fn(model(x), y)
        model.backward(loss_fn.backward())
        opt.step()
    return first, loss_fn(model(x), y)


@pytest.mark.parametrize(
    "make_opt",
    [
        lambda layers: SGD(layers, lr=0.1),
        lambda layers: SGD(layers, lr=0.05, momentum=0.9),
        lambda layers: Adam(layers, lr=0.01),
        lambda layers: Adam(layers, lr=0.01, weight_decay=1e-4),
    ],
    ids=["sgd", "sgd-momentum", "adam", "adamw"],
)
def test_optimizer_reduces_loss(make_opt):
    first, last = _train(make_opt)
    assert last < 0.2 * first
    assert last < 0.15


def test_sgd_step_matches_formula():
    layer = Dense(2, 2, np.random.default_rng(0))
    w0 = layer.W.copy()
    layer.dW[...] = 1.0
    layer.db[...] = 0.0
    SGD([layer], lr=0.5).step()
    np.testing.assert_allclose(layer.W, w0 - 0.5)


def test_adam_first_step_has_size_lr():
    # With bias correction the first Adam step is lr * sign(g), up to eps.
    layer = Dense(3, 2, np.random.default_rng(0))
    w0 = layer.W.copy()
    layer.dW[...] = np.array([[1.0, -2.0], [0.5, 3.0], [-0.1, 10.0]])
    Adam([layer], lr=0.01).step()
    np.testing.assert_allclose(layer.W - w0, -0.01 * np.sign(layer.dW), rtol=1e-6)


def test_invalid_learning_rate():
    with pytest.raises(ValueError):
        SGD([], lr=0.0)
