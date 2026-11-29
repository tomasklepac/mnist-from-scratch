"""PyTorch tests. Skipped when torch is not installed."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from mnist.numpy_nn import mlp  # noqa: E402
from mnist.torch_models import CNN, MLP  # noqa: E402
from mnist.torch_models.models import num_params  # noqa: E402
from mnist.torch_models.train import TorchConfig, train  # noqa: E402
from tests.test_train import _fake_mnist  # noqa: E402


def test_mlp_matches_numpy_parameter_count():
    rng = np.random.default_rng(0)
    assert num_params(MLP([256, 128])) == mlp([784, 256, 128, 10], rng).num_params()


@pytest.mark.parametrize("model", [MLP([64]), CNN((8, 16), hidden=32)])
def test_output_shape(model):
    model.eval()
    assert model(torch.zeros(5, 1, 28, 28)).shape == (5, 10)


def test_mlp_gives_same_logits_as_numpy_with_same_weights():
    rng = np.random.default_rng(0)
    np_model = mlp([784, 32, 10], rng, dtype=np.float32)
    torch_model = MLP([32])
    linears = [m for m in torch_model.net if isinstance(m, torch.nn.Linear)]
    dense = [layer for layer in np_model.layers if layer.params()]
    with torch.no_grad():
        for lin, d in zip(linears, dense, strict=True):
            lin.weight.copy_(torch.from_numpy(d.W.T.copy()))
            lin.bias.copy_(torch.from_numpy(d.b))
    x = rng.uniform(size=(4, 784)).astype(np.float32)
    expected = np_model(x, training=False)
    got = torch_model(torch.from_numpy(x).reshape(-1, 1, 28, 28)).detach().numpy()
    np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(
    "overrides",
    [
        {"model": "mlp", "hidden": [32]},
        {"model": "cnn", "hidden": [32], "channels": [4, 8], "dropout": 0.1},
    ],
    ids=["mlp", "cnn"],
)
def test_train_learns_fake_data(overrides):
    cfg = TorchConfig(epochs=3, val_size=100, batch_size=32, **overrides)
    result = train(cfg, _fake_mnist(), verbose=False)
    assert result["history"][-1]["train_loss"] < result["history"][0]["train_loss"]
    assert result["metrics"]["test_acc"] > 0.9


def test_shipped_configs_are_valid():
    for path in ("configs/torch_mlp.json", "configs/torch_cnn.json"):
        cfg = TorchConfig.from_json(path)
        assert cfg.model in {"mlp", "cnn"}
