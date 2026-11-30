# mnist-from-scratch

[![CI](https://github.com/tomasklepac/mnist-from-scratch/actions/workflows/ci.yml/badge.svg)](https://github.com/tomasklepac/mnist-from-scratch/actions/workflows/ci.yml)

A neural network written in pure NumPy, trained on MNIST and compared with PyTorch models. The best model runs in the browser through ONNX.

Live demo: [mnist-from-scratch.vercel.app](https://mnist-from-scratch.vercel.app)

![Web demo](docs/figures/web_demo.png)

- **NumPy network:** layers, loss, backpropagation, SGD and Adam without an ML framework. Every gradient is checked numerically.
- **PyTorch baselines:** the same MLP and a small CNN, trained with the same data split and batch order.
- **Browser demo:** the CNN exported to ONNX and run with WebAssembly, without a backend.
- **Engineering:** tests, linting and CI for the Python package and the web app, config files, fixed seeds and checksums for the data.

## Results

| Model | Implementation | Parameters | Weights | Epochs | Training time | Test accuracy |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| MLP 784-256-128-10 | NumPy (from scratch) | 235,146 | 0.94 MB | 20 | 113 s | 98.23 % |
| MLP 784-256-128-10 | PyTorch | 235,146 | 0.94 MB | 20 | 31 s | 98.18 % |
| CNN 32-64 conv + 128 dense | PyTorch | 421,834 | 1.69 MB | 12 | 386 s | 99.30 % |

Hardware: AMD Ryzen 5 5500U, CPU only. All runs use the same validation split (5,000 images), seed, batch size (128), optimizer (Adam, lr 1e-3, weight decay 1e-4) and cosine learning rate schedule. Test accuracy is measured after the last epoch, on the official 10,000 test images. The table is one run per model, so small differences between models are not significant.

Observations:

- The NumPy and PyTorch MLPs reach nearly the same accuracy: 177 and 182 errors. The evidence for correct backpropagation is the numerical gradient check in the tests.
- In these runs PyTorch was faster: a median of 1.5 s per epoch against 5.5 s for NumPy. Times depend on the load of the laptop. An earlier NumPy run with the same config took 78 s in total instead of 113 s.
- Both MLPs reach 100 % training accuracy. Their validation loss is lowest at epoch 7 (NumPy) and 6 (PyTorch), then it rises, so they overfit.
- The CNN makes 70 errors. It has a different architecture, dropout and batch normalisation, and the effect of each part was not measured separately.
- The most common NumPy MLP error is a 5 read as a 3 (11 times).

### Learning curves

NumPy MLP:

![NumPy MLP learning curves](docs/figures/numpy_mlp_curves.png)

PyTorch CNN:

![PyTorch CNN learning curves](docs/figures/torch_cnn_curves.png)

### Confusion matrices

| NumPy MLP (177 errors) | PyTorch CNN (70 errors) |
| --- | --- |
| ![NumPy MLP confusion matrix](docs/figures/numpy_mlp_confusion.png) | ![PyTorch CNN confusion matrix](docs/figures/torch_cnn_confusion.png) |

## Backpropagation in the NumPy model

Each layer has a `forward` and a `backward` method. `backward` receives the gradient of the loss $L$ with respect to the layer output and returns the gradient with respect to its input. The batch size is $N$, with one example per row.

**Dense** ([`layers.py`](src/mnist/numpy_nn/layers.py)), with $Y = XW + b$ and $G = \partial L / \partial Y$:

$$
\frac{\partial L}{\partial W} = X^\top G, \qquad
\frac{\partial L}{\partial b} = \sum_{i=1}^{N} G_i, \qquad
\frac{\partial L}{\partial X} = G W^\top
$$

**ReLU** passes the gradient only where the input was positive:

$$
\frac{\partial L}{\partial X} = G \odot [X > 0]
$$

**Softmax and cross-entropy** ([`losses.py`](src/mnist/numpy_nn/losses.py)) are one step. For logits $Z$, probabilities $P = \mathrm{softmax}(Z)$ and one-hot labels $T$:

$$
L = -\frac{1}{N} \sum_{i=1}^{N} \sum_{k} T_{ik} \log P_{ik}, \qquad
\frac{\partial L}{\partial Z} = \frac{P - T}{N}
$$

The loss subtracts the row maximum from the logits before the exponential, so large logits do not overflow.

**Gradient check** ([`test_gradients.py`](tests/test_gradients.py)): each analytic gradient must match the central difference below with a relative error under $10^{-6}$ ($h = 10^{-6}$, `float64`).

$$
\frac{\partial L}{\partial \theta} \approx \frac{L(\theta + h) - L(\theta - h)}{2h}
$$

## Project structure

```
src/mnist/numpy_nn/       layers, loss, optimizers and model in NumPy
src/mnist/torch_models/   PyTorch models, training, ONNX export
src/mnist/                data download, NumPy training, metrics, plots, results table
configs/                  one JSON config per model
tests/                    pytest suite with numerical gradient checks
web/                      Next.js demo
```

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

PyTorch baselines (CPU build):

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
mnist-train-torch --config configs/torch_mlp.json
mnist-train-torch --config configs/torch_cnn.json
mnist-results runs/numpy_mlp runs/torch_mlp runs/torch_cnn   # prints the table above
```

The config fixes the seed, the validation split and the batch order. Repeated runs of the NumPy model on the same machine gave the same test loss and accuracy. Times differ between runs, and results can differ slightly on other hardware.

## ONNX export

The CNN is exported to ONNX for in-browser inference and checked against PyTorch on the full test set:

```bash
pip install -e ".[onnx]"             # also needs torch and runs/torch_cnn from above
mnist-export runs/torch_cnn          # writes runs/torch_cnn/model.onnx and verifies it
```

| Input | Output |
| --- | --- |
| `input`: `float32 [batch, 1, 28, 28]`, white digit on black, values in [0, 1] | `logits`: `float32 [batch, 10]`, apply softmax for probabilities |

Verification on the 10,000 test images: identical predictions, maximum absolute difference of the logits 1e-5, accuracy 99.30 % in both runtimes. The exported graph has only `Conv`, `MaxPool`, `Relu`, `Reshape` and `Gemm` nodes (opset 18). Batch normalisation is folded into the convolutions and dropout is removed.

## Web demo

[`web/`](web) is a Next.js app that runs the exported CNN in the browser with `onnxruntime-web` (WebAssembly). There is no backend: the build is a static site.

A drawing does not look like an MNIST digit, so the app prepares it the same way MNIST was prepared ([`web/lib/preprocess.ts`](web/lib/preprocess.ts)):

1. Crop the drawing to its bounding box.
2. Scale it to fit a 20 x 20 box, keeping the aspect ratio (area averaging).
3. Place it in a 28 x 28 image so that its centre of mass is in the middle.

The page shows this 28 x 28 model input next to the prediction.

```bash
cd web
npm install
npm run dev        # http://localhost:3000
npm test           # preprocessing unit tests
npm run build      # static site in web/out/
```

After retraining, copy the new model with `mnist-export runs/torch_cnn --out web/public/model.onnx`.

## License

MIT
