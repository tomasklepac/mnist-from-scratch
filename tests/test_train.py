import json

import numpy as np
import pytest

from mnist.data import MNIST
from mnist.metrics import accuracy, confusion_matrix
from mnist.train import Config, learning_rate, save_run, train


def _fake_mnist(n_train: int = 600, n_test: int = 200, seed: int = 0) -> MNIST:
    """Each class lights up its own block of pixels, plus noise. Easy to learn."""
    rng = np.random.default_rng(seed)

    def make(n):
        y = rng.integers(0, 10, n)
        x = rng.uniform(0, 0.3, size=(n, 784)).astype(np.float32)
        for c in range(10):
            x[y == c, c * 78 : (c + 1) * 78] += 0.7
        return x, y

    x_train, y_train = make(n_train)
    x_test, y_test = make(n_test)
    return MNIST(x_train, y_train, x_test, y_test)


def _small_config(**kw) -> Config:
    return Config(**{"hidden": [32], "epochs": 3, "val_size": 100, "batch_size": 32, **kw})


def test_train_learns_fake_data():
    result = train(_small_config(), _fake_mnist(), verbose=False)
    assert len(result["history"]) == 3
    assert result["history"][-1]["train_loss"] < result["history"][0]["train_loss"]
    assert result["metrics"]["test_acc"] > 0.95
    assert result["confusion_matrix"].sum() == 200


def test_training_is_reproducible():
    a = train(_small_config(), _fake_mnist(), verbose=False)
    b = train(_small_config(), _fake_mnist(), verbose=False)
    assert [r["train_loss"] for r in a["history"]] == [r["train_loss"] for r in b["history"]]


def test_sgd_optimizer_runs():
    result = train(_small_config(optimizer="sgd", lr=0.05), _fake_mnist(), verbose=False)
    assert result["metrics"]["test_acc"] > 0.9


def test_cosine_schedule_endpoints():
    cfg = Config(lr=1e-3, epochs=10, lr_schedule="cosine")
    assert learning_rate(cfg, 0) == pytest.approx(1e-3)
    assert learning_rate(cfg, 5) == pytest.approx(5e-4)
    assert learning_rate(Config(lr_schedule="constant", lr=0.1), 7) == 0.1


def test_config_rejects_unknown_keys(tmp_path):
    path = tmp_path / "c.json"
    path.write_text(json.dumps({"epochz": 3}))
    with pytest.raises(ValueError, match="epochz"):
        Config.from_json(path)


def test_shipped_config_is_valid():
    cfg = Config.from_json("configs/numpy_mlp.json")
    assert cfg.epochs > 0


def test_save_run_writes_all_files(tmp_path):
    cfg = _small_config(epochs=1, name="smoke")
    run_dir = save_run(cfg, train(cfg, _fake_mnist(), verbose=False), tmp_path)
    for name in (
        "config.json",
        "history.json",
        "metrics.json",
        "model.npz",
        "confusion_matrix.npy",
    ):
        assert (run_dir / name).exists()
    assert json.loads((run_dir / "metrics.json").read_text())["model_bytes"] > 0


def test_metrics():
    y_true = np.array([0, 1, 2, 2])
    y_pred = np.array([0, 2, 2, 2])
    assert accuracy(y_true, y_pred) == 0.75
    cm = confusion_matrix(y_true, y_pred, num_classes=3)
    np.testing.assert_array_equal(cm, [[1, 0, 0], [0, 0, 1], [0, 0, 2]])
