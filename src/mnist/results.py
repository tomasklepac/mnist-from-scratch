"""Build a Markdown results table from training runs.

Example::

    mnist-results runs/numpy_mlp runs/torch_mlp runs/torch_cnn
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

IMPLEMENTATION = {"numpy": "NumPy (from scratch)", "torch": "PyTorch"}


def describe(config: dict) -> str:
    if config.get("model", "mlp") == "cnn":
        c1, c2 = config["channels"]
        return f"CNN {c1}-{c2} conv + {config['hidden'][0]} dense"
    return "MLP " + "-".join(str(n) for n in [784, *config["hidden"], 10])


def load_run(run_dir: Path) -> dict:
    config = json.loads((run_dir / "config.json").read_text())
    metrics = json.loads((run_dir / "metrics.json").read_text())
    return {
        "model": describe(config),
        "implementation": IMPLEMENTATION["torch" if "torch" in metrics else "numpy"],
        "params": metrics["num_params"],
        "size_mb": metrics["model_bytes"] / 1e6,
        "epochs": config["epochs"],
        "seconds": metrics["train_seconds"],
        "test_acc": metrics["test_acc"],
        "cpu": metrics.get("hardware", {}).get("cpu", "unknown"),
    }


def markdown_table(rows: list[dict]) -> str:
    header = ["Model", "Implementation", "Parameters", "Weights", "Epochs", "Training time"]
    lines = [
        "| " + " | ".join([*header, "Test accuracy"]) + " |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        lines.append(
            f"| {r['model']} | {r['implementation']} | {r['params']:,} | "
            f"{r['size_mb']:.2f} MB | {r['epochs']} | {r['seconds']:.0f} s | "
            f"{100 * r['test_acc']:.2f} % |"
        )
    cpus = sorted({r["cpu"] for r in rows})
    lines.append("")
    lines.append(f"Hardware: {', '.join(cpus)}, CPU only.")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Print a Markdown table of training runs.")
    parser.add_argument("run_dirs", type=Path, nargs="+")
    args = parser.parse_args(argv)
    print(markdown_table([load_run(d) for d in args.run_dirs]))


if __name__ == "__main__":
    main()
