import numpy as np
import pytest

from mnist.numpy_nn import CrossEntropyLoss, Dense, ReLU, Softmax, mlp, softmax


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def test_dense_shapes(rng):
    layer = Dense(784, 32, rng)
    x = rng.normal(size=(5, 784))
    y = layer(x)
    assert y.shape == (5, 32)
    dx = layer.backward(np.ones_like(y))
    assert dx.shape == x.shape
    assert layer.dW.shape == layer.W.shape
    assert layer.db.shape == layer.b.shape


def test_dense_he_init_scale():
    layer = Dense(1000, 1000, np.random.default_rng(0))
    assert layer.W.std() == pytest.approx(np.sqrt(2 / 1000), rel=0.02)
    np.testing.assert_array_equal(layer.b, 0.0)


def test_relu_forward_and_backward():
    relu = ReLU()
    x = np.array([[-2.0, 0.0, 3.0]])
    np.testing.assert_array_equal(relu(x), [[0.0, 0.0, 3.0]])
    np.testing.assert_array_equal(relu.backward(np.ones_like(x)), [[0.0, 0.0, 1.0]])


def test_softmax_rows_sum_to_one(rng):
    y = Softmax()(rng.normal(size=(4, 10)) * 50)
    np.testing.assert_allclose(y.sum(axis=1), 1.0)
    assert (y >= 0).all()


def test_softmax_is_stable_for_large_logits():
    y = softmax(np.array([[1000.0, 1000.0], [-1000.0, 0.0]]))
    assert np.isfinite(y).all()
    np.testing.assert_allclose(y[0], [0.5, 0.5])


def test_cross_entropy_uniform_logits_is_log_k():
    loss = CrossEntropyLoss()(np.zeros((8, 10)), np.arange(8))
    assert loss == pytest.approx(np.log(10))


def test_cross_entropy_confident_correct_is_near_zero():
    logits = np.full((2, 10), -20.0)
    logits[[0, 1], [3, 7]] = 20.0
    assert CrossEntropyLoss()(logits, np.array([3, 7])) < 1e-12


def test_cross_entropy_gradient_rows_sum_to_zero(rng):
    loss = CrossEntropyLoss()
    loss(rng.normal(size=(6, 10)), rng.integers(0, 10, 6))
    np.testing.assert_allclose(loss.backward().sum(axis=1), 0.0, atol=1e-12)


def test_mlp_structure_and_param_count(rng):
    model = mlp([784, 128, 10], rng)
    assert [type(layer).__name__ for layer in model.layers] == ["Dense", "ReLU", "Dense"]
    assert model.num_params() == 784 * 128 + 128 + 128 * 10 + 10
    assert model(rng.normal(size=(3, 784))).shape == (3, 10)


def test_predict_returns_class_indices(rng):
    model = mlp([784, 16, 10], rng)
    pred = model.predict(rng.normal(size=(5000, 784)), batch_size=1000)
    assert pred.shape == (5000,)
    assert pred.min() >= 0 and pred.max() <= 9


def test_save_and_load_round_trip(rng, tmp_path):
    a = mlp([20, 8, 3], rng)
    b = mlp([20, 8, 3], np.random.default_rng(1))
    a.save(tmp_path / "model.npz")
    b.load(tmp_path / "model.npz")
    x = rng.normal(size=(4, 20))
    np.testing.assert_array_equal(a(x), b(x))


def test_load_rejects_wrong_architecture(rng, tmp_path):
    mlp([20, 8, 3], rng).save(tmp_path / "model.npz")
    with pytest.raises(ValueError):
        mlp([20, 9, 3], rng).load(tmp_path / "model.npz")


def test_backward_before_forward_raises(rng):
    with pytest.raises(RuntimeError):
        Dense(3, 2, rng).backward(np.ones((1, 2)))
