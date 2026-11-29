# mnist-from-scratch

[![CI](https://github.com/tomasklepac/mnist-from-scratch/actions/workflows/ci.yml/badge.svg)](https://github.com/tomasklepac/mnist-from-scratch/actions/workflows/ci.yml)

A neural network written in pure NumPy, trained on MNIST and compared with PyTorch models. The best model runs in the browser through ONNX.

Work in progress. See the [milestones](https://github.com/tomasklepac/mnist-from-scratch/milestones) for the plan.

## Current result

| Model | Implementation | Parameters | Test accuracy | Training time |
| --- | --- | ---: | ---: | ---: |
| MLP 784-256-128-10 | NumPy | 235,146 | 98.23 % | 78 s (CPU) |

![Learning curves](docs/figures/numpy_mlp_curves.png)

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

mnist-download                                 # about 11 MB, cached in data/
mnist-train --config configs/numpy_mlp.json    # writes runs/numpy_mlp/
mnist-plot runs/numpy_mlp --out docs/figures
pytest
```

Training is reproducible: the config fixes the seed, the validation split and the batch order.

## License

MIT
