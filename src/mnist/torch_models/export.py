"""Export a trained PyTorch run to ONNX and verify it with onnxruntime.

Example::

    mnist-export runs/torch_cnn --out runs/torch_cnn/model.onnx

The ONNX model has one input and one output:

- ``input``: ``float32 [batch, 1, 28, 28]``, white digit on black, values in [0, 1]
  (the same format as the MNIST training images)
- ``logits``: ``float32 [batch, 10]``, unnormalised scores; apply softmax for
  probabilities

The batch dimension is dynamic.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch
from torch import nn

from mnist import data as mnist_data
from mnist.torch_models.models import build_model
from mnist.torch_models.train import TorchConfig

INPUT_NAME = "input"
OUTPUT_NAME = "logits"
OPSET = 18


def load_run(run_dir: str | Path) -> tuple[nn.Module, TorchConfig]:
    """Rebuild the model from ``config.json`` and load ``model.pt``."""
    run_dir = Path(run_dir)
    raw = json.loads((run_dir / "config.json").read_text())
    cfg = TorchConfig(**{f.name: raw[f.name] for f in fields(TorchConfig) if f.name in raw})
    model = build_model(cfg.model, cfg.hidden, cfg.channels, cfg.dropout)
    model.load_state_dict(torch.load(run_dir / "model.pt", weights_only=True))
    model.eval()
    return model, cfg


def export_onnx(model: nn.Module, path: str | Path) -> Path:
    """Write ``model`` to ``path`` as a single self-contained ONNX file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    model.eval()
    example = torch.zeros(1, 1, 28, 28)
    torch.onnx.export(
        model,
        (example,),
        path,
        input_names=[INPUT_NAME],
        output_names=[OUTPUT_NAME],
        dynamic_shapes={"x": {0: torch.export.Dim("batch", min=1, max=4096)}},
        opset_version=OPSET,
        dynamo=True,
        external_data=False,
        verbose=False,
    )
    import onnx

    onnx.checker.check_model(onnx.load(path))
    return path


def onnx_logits(path: str | Path, x: np.ndarray, batch_size: int = 1000) -> np.ndarray:
    """Run the ONNX model with onnxruntime on ``x`` of shape ``(N, 784)`` or ``(N, 1, 28, 28)``."""
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    x = x.reshape(-1, 1, 28, 28).astype(np.float32)
    out = [
        session.run([OUTPUT_NAME], {INPUT_NAME: x[i : i + batch_size]})[0]
        for i in range(0, len(x), batch_size)
    ]
    return np.concatenate(out)


@torch.no_grad()
def torch_logits(model: nn.Module, x: np.ndarray, batch_size: int = 1000) -> np.ndarray:
    model.eval()
    x = torch.from_numpy(x.reshape(-1, 1, 28, 28).astype(np.float32))
    return torch.cat([model(x[i : i + batch_size]) for i in range(0, len(x), batch_size)]).numpy()


def verify(model: nn.Module, path: str | Path, x: np.ndarray, y: np.ndarray | None = None) -> dict:
    """Compare PyTorch and onnxruntime outputs on the same inputs."""
    ref = torch_logits(model, x)
    got = onnx_logits(path, x)
    report = {
        "samples": len(x),
        "max_abs_diff": float(np.abs(ref - got).max()),
        "same_predictions": float((ref.argmax(1) == got.argmax(1)).mean()),
    }
    if y is not None:
        report["torch_acc"] = float((ref.argmax(1) == y).mean())
        report["onnx_acc"] = float((got.argmax(1) == y).mean())
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Export a PyTorch run to ONNX and verify it.")
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--out", type=Path, default=None, help="default: <run_dir>/model.onnx")
    parser.add_argument("--data-dir", type=Path, default=mnist_data.DEFAULT_DATA_DIR)
    parser.add_argument("--tolerance", type=float, default=1e-4)
    args = parser.parse_args(argv)

    model, cfg = load_run(args.run_dir)
    path = export_onnx(model, args.out or args.run_dir / "model.onnx")
    print(f"wrote {path} ({path.stat().st_size / 1e6:.2f} MB)")

    dataset = mnist_data.load(args.data_dir)
    report = verify(model, path, dataset.x_test, dataset.y_test)
    print(json.dumps(report, indent=2))
    if report["max_abs_diff"] > args.tolerance or report["same_predictions"] < 1.0:
        raise SystemExit("ONNX output differs from PyTorch")


if __name__ == "__main__":
    main()
