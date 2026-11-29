"""Train the NumPy MLP on MNIST.

Example::

    mnist-train --config configs/numpy_mlp.json
    mnist-train --config configs/numpy_mlp.json --epochs 5 --lr 3e-3

Every run writes to ``runs/<name>/``:

- ``config.json``   the exact config used
- ``model.npz``     trained weights
- ``history.json``  loss and accuracy per epoch
- ``metrics.json``  test accuracy, training time, model size
- ``confusion_matrix.npy``
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import numpy as np

from mnist import data as mnist_data
from mnist.metrics import accuracy, confusion_matrix
from mnist.numpy_nn import SGD, Adam, CrossEntropyLoss, Optimizer, Sequential, mlp

NUM_CLASSES = 10
INPUT_SIZE = 784


@dataclass
class Config:
    name: str = "numpy_mlp"
    seed: int = 0
    hidden: list[int] = field(default_factory=lambda: [256, 128])
    optimizer: str = "adam"
    lr: float = 1e-3
    momentum: float = 0.9
    weight_decay: float = 0.0
    lr_schedule: str = "cosine"
    batch_size: int = 128
    epochs: int = 20
    val_size: int = 5000

    @classmethod
    def from_json(cls, path: str | Path) -> Config:
        raw = json.loads(Path(path).read_text())
        known = {f.name for f in fields(cls)}
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        return cls(**raw)


def make_optimizer(cfg: Config, model: Sequential) -> Optimizer:
    if cfg.optimizer == "adam":
        return Adam(model.layers, lr=cfg.lr, weight_decay=cfg.weight_decay)
    if cfg.optimizer == "sgd":
        return SGD(model.layers, lr=cfg.lr, momentum=cfg.momentum, weight_decay=cfg.weight_decay)
    raise ValueError(f"unknown optimizer: {cfg.optimizer}")


def learning_rate(cfg: Config, epoch: int) -> float:
    """Learning rate for a 0-based epoch."""
    if cfg.lr_schedule == "constant":
        return cfg.lr
    if cfg.lr_schedule == "cosine":
        return 0.5 * cfg.lr * (1.0 + math.cos(math.pi * epoch / cfg.epochs))
    raise ValueError(f"unknown lr_schedule: {cfg.lr_schedule}")


def split_train_val(dataset: mnist_data.MNIST, val_size: int, rng: np.random.Generator):
    """Fixed train/validation split of the official training set."""
    perm = rng.permutation(len(dataset.x_train))
    val_idx, train_idx = perm[:val_size], perm[val_size:]
    return (
        dataset.x_train[train_idx],
        dataset.y_train[train_idx],
        dataset.x_train[val_idx],
        dataset.y_train[val_idx],
    )


def print_epoch(row: dict) -> None:
    print(
        f"epoch {row['epoch']:3d}  lr {row['lr']:.2e}  "
        f"train loss {row['train_loss']:.4f} acc {row['train_acc']:.4f}  "
        f"val loss {row['val_loss']:.4f} acc {row['val_acc']:.4f}  "
        f"{row['seconds']:.1f}s",
        flush=True,
    )


def evaluate(model: Sequential, x: np.ndarray, y: np.ndarray, batch_size: int = 2048):
    """Mean loss and accuracy over a dataset, in batches."""
    loss_fn = CrossEntropyLoss()
    total_loss, correct = 0.0, 0
    for i in range(0, len(x), batch_size):
        logits = model(x[i : i + batch_size], training=False)
        yb = y[i : i + batch_size]
        total_loss += loss_fn(logits, yb) * len(yb)
        correct += int((logits.argmax(axis=1) == yb).sum())
    return total_loss / len(x), correct / len(x)


def train(cfg: Config, dataset: mnist_data.MNIST, verbose: bool = True) -> dict:
    """Train a model and return it with its history and test metrics."""
    rng = np.random.default_rng(cfg.seed)

    x_train, y_train, x_val, y_val = split_train_val(dataset, cfg.val_size, rng)

    model = mlp([INPUT_SIZE, *cfg.hidden, NUM_CLASSES], rng, dtype=np.float32)
    opt = make_optimizer(cfg, model)
    loss_fn = CrossEntropyLoss()

    history: list[dict] = []
    start = time.perf_counter()
    for epoch in range(cfg.epochs):
        opt.lr = learning_rate(cfg, epoch)
        epoch_start = time.perf_counter()
        order = rng.permutation(len(x_train))
        total_loss, correct = 0.0, 0
        for i in range(0, len(order), cfg.batch_size):
            idx = order[i : i + cfg.batch_size]
            xb, yb = x_train[idx], y_train[idx]
            logits = model(xb)
            total_loss += loss_fn(logits, yb) * len(idx)
            correct += int((logits.argmax(axis=1) == yb).sum())
            model.backward(loss_fn.backward())
            opt.step()

        val_loss, val_acc = evaluate(model, x_val, y_val) if len(x_val) else (math.nan, math.nan)
        row = {
            "epoch": epoch + 1,
            "lr": opt.lr,
            "train_loss": total_loss / len(x_train),
            "train_acc": correct / len(x_train),
            "val_loss": val_loss,
            "val_acc": val_acc,
            "seconds": time.perf_counter() - epoch_start,
        }
        history.append(row)
        if verbose:
            print_epoch(row)
    train_seconds = time.perf_counter() - start

    y_pred = model.predict(dataset.x_test)
    test_loss, _ = evaluate(model, dataset.x_test, dataset.y_test)
    metrics = {
        "test_loss": test_loss,
        "test_acc": accuracy(dataset.y_test, y_pred),
        "train_seconds": train_seconds,
        "num_params": model.num_params(),
    }
    return {
        "model": model,
        "history": history,
        "metrics": metrics,
        "confusion_matrix": confusion_matrix(dataset.y_test, y_pred, NUM_CLASSES),
    }


def cpu_name() -> str:
    """Readable CPU model name, e.g. 'AMD Ryzen 5 5500U with Radeon Graphics'."""
    try:
        if platform.system() == "Windows":
            import winreg

            key = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            )
            return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        if platform.system() == "Linux":
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def hardware() -> dict:
    """Short description of the machine, stored with the metrics."""
    return {
        "cpu": cpu_name(),
        "cpu_count": os.cpu_count(),
        "os": platform.system(),
        "python": platform.python_version(),
        "numpy": np.__version__,
    }


def save_run(
    cfg: Config,
    result: dict,
    out_dir: Path,
    save_model: Callable[[Path], None] | None = None,
    model_file: str = "model.npz",
) -> Path:
    """Write config, weights, history, metrics and confusion matrix to ``out_dir/cfg.name``.

    ``save_model`` writes the weights. By default it calls ``result["model"].save``.
    """
    run_dir = out_dir / cfg.name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2) + "\n")
    (run_dir / "history.json").write_text(json.dumps(result["history"], indent=2) + "\n")
    model_path = run_dir / model_file
    (save_model or result["model"].save)(model_path)
    np.save(run_dir / "confusion_matrix.npy", result["confusion_matrix"])
    metrics = dict(
        result["metrics"],
        model_bytes=model_path.stat().st_size,
        hardware=hardware(),
    )
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    return run_dir


def parse_args(argv: list[str] | None, config_cls: type[Config], description: str):
    """Read ``--config`` and apply CLI overrides. Returns ``(cfg, args)``."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=Path, help="JSON config file")
    parser.add_argument("--data-dir", type=Path, default=mnist_data.DEFAULT_DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=Path("runs"))
    for name in ("name", "seed", "lr", "epochs", "batch_size", "optimizer"):
        parser.add_argument(f"--{name.replace('_', '-')}", dest=name, default=None)
    args = parser.parse_args(argv)

    cfg = config_cls.from_json(args.config) if args.config else config_cls()
    for f in fields(cfg):
        value = getattr(args, f.name, None)
        if value is not None:
            setattr(cfg, f.name, type(getattr(cfg, f.name))(value))
    return cfg, args


def main(argv: list[str] | None = None) -> None:
    cfg, args = parse_args(argv, Config, "Train the NumPy MLP on MNIST.")
    print(json.dumps(asdict(cfg)))
    dataset = mnist_data.load(args.data_dir)
    result = train(cfg, dataset)
    run_dir = save_run(cfg, result, args.out_dir)
    m = result["metrics"]
    print(f"test acc {m['test_acc']:.4f}  time {m['train_seconds']:.1f}s  -> {run_dir}")


if __name__ == "__main__":
    main()
