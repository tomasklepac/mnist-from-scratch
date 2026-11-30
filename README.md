# mnist-from-scratch

[![CI](https://github.com/tomasklepac/mnist-from-scratch/actions/workflows/ci.yml/badge.svg)](https://github.com/tomasklepac/mnist-from-scratch/actions/workflows/ci.yml)

A neural network written in pure NumPy, trained on MNIST and compared with PyTorch models. The best model runs in the browser through ONNX.

Live demo: [mnist-from-scratch.vercel.app](https://mnist-from-scratch.vercel.app)

Work in progress. See the [milestones](https://github.com/tomasklepac/mnist-from-scratch/milestones) for the plan.

## Results

| Model | Implementation | Parameters | Weights | Epochs | Training time | Test accuracy |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| MLP 784-256-128-10 | NumPy (from scratch) | 235,146 | 0.94 MB | 20 | 113 s | 98.23 % |
| MLP 784-256-128-10 | PyTorch | 235,146 | 0.94 MB | 20 | 31 s | 98.18 % |
| CNN 32-64 conv + 128 dense | PyTorch | 421,834 | 1.69 MB | 12 | 386 s | 99.30 % |

Hardware: AMD Ryzen 5 5500U, CPU only. All runs use the same validation split (5,000 images), seed, batch size (128), optimizer (Adam, lr 1e-3, weight decay 1e-4) and cosine learning rate schedule. Test accuracy is measured once, on the official 10,000 test images.

Observations:

- The NumPy MLP and the PyTorch MLP reach the same accuracy. The difference of 0.05 % is 5 test images. Together with the gradient checks in the tests, this shows that the hand-written backpropagation is correct.
- PyTorch trains the same MLP about 3.6 times faster on the same CPU, mainly because of fused, multi-threaded kernels.
- Both MLPs fit the training set completely and the validation loss stops falling after about 7 epochs. The CNN, with dropout and batch normalisation, overfits much less and makes 2.5 times fewer errors on the test set.

### Learning curves

NumPy MLP:

![NumPy MLP learning curves](docs/figures/numpy_mlp_curves.png)

PyTorch CNN:

![PyTorch CNN learning curves](docs/figures/torch_cnn_curves.png)

### Confusion matrices

| NumPy MLP (177 errors) | PyTorch CNN (70 errors) |
| --- | --- |
| ![NumPy MLP confusion matrix](docs/figures/numpy_mlp_confusion.png) | ![PyTorch CNN confusion matrix](docs/figures/torch_cnn_confusion.png) |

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

Training is reproducible: the config fixes the seed, the validation split and the batch order.

## ONNX export

The CNN is exported to ONNX for in-browser inference and checked against PyTorch on the full test set:

```bash
pip install -e ".[onnx]"
mnist-export runs/torch_cnn          # writes runs/torch_cnn/model.onnx and verifies it
```

| Input | Output |
| --- | --- |
| `input`: `float32 [batch, 1, 28, 28]`, white digit on black, values in [0, 1] | `logits`: `float32 [batch, 10]`, apply softmax for probabilities |

Verification on the 10,000 test images: identical predictions, maximum absolute difference of the logits 1e-5, accuracy 99.30 % in both runtimes. The exported graph has only `Conv`, `MaxPool`, `Relu`, `Reshape` and `Gemm` nodes (opset 18). Batch normalisation is folded into the convolutions and dropout is removed.

## Web demo

[`web/`](web) is a Next.js app that runs the exported CNN in the browser with `onnxruntime-web` (WebAssembly). There is no backend: the build is a static site.

![Web demo](docs/figures/web_demo.png)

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
