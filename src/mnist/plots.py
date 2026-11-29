"""Plot learning curves and the confusion matrix of a training run.

Example::

    mnist-plot runs/numpy_mlp --out docs/figures
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _pyplot():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("matplotlib is needed: pip install -e '.[dev]'") from exc
    return plt


def plot_history(history: list[dict], title: str, path: Path) -> None:
    plt = _pyplot()
    epochs = [r["epoch"] for r in history]
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(10, 3.6), constrained_layout=True)
    ax_loss.plot(epochs, [r["train_loss"] for r in history], label="train")
    ax_loss.plot(epochs, [r["val_loss"] for r in history], label="validation")
    ax_loss.set(xlabel="epoch", ylabel="cross-entropy loss", yscale="log", title="Loss")
    ax_acc.plot(epochs, [100 * r["train_acc"] for r in history], label="train")
    ax_acc.plot(epochs, [100 * r["val_acc"] for r in history], label="validation")
    ax_acc.set(xlabel="epoch", ylabel="accuracy (%)", title="Accuracy")
    for ax in (ax_loss, ax_acc):
        ax.xaxis.get_major_locator().set_params(integer=True)
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle(title)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion(cm: np.ndarray, title: str, path: Path) -> None:
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=(5.6, 5), constrained_layout=True)
    # Log colour scale, so the few errors are visible next to the large diagonal.
    im = ax.imshow(np.log1p(cm), cmap="Blues")
    n = len(cm)
    for i in range(n):
        for j in range(n):
            if cm[i, j]:
                colour = "white" if cm[i, j] > cm.max() / 4 else "black"
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7, color=colour)
    ax.set(
        xticks=range(n),
        yticks=range(n),
        xlabel="predicted",
        ylabel="true",
        title=title,
    )
    fig.colorbar(im, ax=ax, label="log(1 + count)", shrink=0.8)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Plot a training run.")
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--out", type=Path, default=None, help="output folder (default: run_dir)")
    args = parser.parse_args(argv)

    out = args.out or args.run_dir
    out.mkdir(parents=True, exist_ok=True)
    name = args.run_dir.name
    history = json.loads((args.run_dir / "history.json").read_text())
    metrics = json.loads((args.run_dir / "metrics.json").read_text())
    cm = np.load(args.run_dir / "confusion_matrix.npy")

    plot_history(history, f"{name}: learning curves", out / f"{name}_curves.png")
    plot_confusion(
        cm,
        f"{name}: test accuracy {100 * metrics['test_acc']:.2f} %",
        out / f"{name}_confusion.png",
    )
    print(f"wrote {out / f'{name}_curves.png'} and {out / f'{name}_confusion.png'}")


if __name__ == "__main__":
    main()
