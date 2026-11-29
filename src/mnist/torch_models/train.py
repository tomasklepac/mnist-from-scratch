"""Train the PyTorch baselines with the same data split, seed and schedule
as the NumPy model.

Example::

    mnist-train-torch --config configs/torch_mlp.json
    mnist-train-torch --config configs/torch_cnn.json
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import torch
from torch import nn

from mnist import data as mnist_data
from mnist.metrics import accuracy, confusion_matrix
from mnist.torch_models.models import build_model, num_params
from mnist.train import (
    NUM_CLASSES,
    Config,
    learning_rate,
    parse_args,
    print_epoch,
    save_run,
    split_train_val,
)


@dataclass
class TorchConfig(Config):
    name: str = "torch_mlp"
    model: str = "mlp"
    channels: list[int] = field(default_factory=lambda: [32, 64])
    dropout: float = 0.0


def _images(x: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(x).reshape(-1, 1, 28, 28)


def make_optimizer(cfg: TorchConfig, model: nn.Module) -> torch.optim.Optimizer:
    if cfg.optimizer == "adam":
        # AdamW matches the decoupled weight decay of the NumPy Adam.
        return torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    if cfg.optimizer == "sgd":
        return torch.optim.SGD(
            model.parameters(), lr=cfg.lr, momentum=cfg.momentum, weight_decay=cfg.weight_decay
        )
    raise ValueError(f"unknown optimizer: {cfg.optimizer}")


@torch.no_grad()
def evaluate(model: nn.Module, x: np.ndarray, y: np.ndarray, batch_size: int = 2048):
    """Mean loss, accuracy and predictions over a dataset."""
    model.eval()
    total_loss, preds = 0.0, []
    for i in range(0, len(x), batch_size):
        logits = model(_images(x[i : i + batch_size]))
        yb = torch.from_numpy(y[i : i + batch_size])
        total_loss += nn.functional.cross_entropy(logits, yb, reduction="sum").item()
        preds.append(logits.argmax(dim=1).numpy())
    pred = np.concatenate(preds)
    return total_loss / len(x), accuracy(y, pred), pred


def train(cfg: TorchConfig, dataset: mnist_data.MNIST, verbose: bool = True) -> dict:
    rng = np.random.default_rng(cfg.seed)
    torch.manual_seed(cfg.seed)
    x_train, y_train, x_val, y_val = split_train_val(dataset, cfg.val_size, rng)

    model = build_model(cfg.model, cfg.hidden, cfg.channels, cfg.dropout)
    opt = make_optimizer(cfg, model)

    history: list[dict] = []
    start = time.perf_counter()
    for epoch in range(cfg.epochs):
        lr = learning_rate(cfg, epoch)
        for group in opt.param_groups:
            group["lr"] = lr
        model.train()
        epoch_start = time.perf_counter()
        order = rng.permutation(len(x_train))
        total_loss, correct = 0.0, 0
        for i in range(0, len(order), cfg.batch_size):
            idx = order[i : i + cfg.batch_size]
            xb, yb = _images(x_train[idx]), torch.from_numpy(y_train[idx])
            logits = model(xb)
            loss = nn.functional.cross_entropy(logits, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total_loss += loss.item() * len(idx)
            correct += int((logits.argmax(dim=1) == yb).sum())

        val_loss, val_acc, _ = evaluate(model, x_val, y_val)
        row = {
            "epoch": epoch + 1,
            "lr": lr,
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

    test_loss, test_acc, pred = evaluate(model, dataset.x_test, dataset.y_test)
    return {
        "model": model,
        "history": history,
        "metrics": {
            "test_loss": test_loss,
            "test_acc": test_acc,
            "train_seconds": train_seconds,
            "num_params": num_params(model),
            "torch": torch.__version__,
            "torch_threads": torch.get_num_threads(),
        },
        "confusion_matrix": confusion_matrix(dataset.y_test, pred, NUM_CLASSES),
    }


def main(argv: list[str] | None = None) -> None:
    cfg, args = parse_args(argv, TorchConfig, "Train a PyTorch baseline on MNIST.")
    print(json.dumps(asdict(cfg)))
    dataset = mnist_data.load(args.data_dir)
    result = train(cfg, dataset)
    run_dir = save_run(
        cfg,
        result,
        args.out_dir,
        save_model=lambda path: torch.save(result["model"].state_dict(), path),
        model_file="model.pt",
    )
    m = result["metrics"]
    print(f"test acc {m['test_acc']:.4f}  time {m['train_seconds']:.1f}s  -> {run_dir}")


if __name__ == "__main__":
    main()
