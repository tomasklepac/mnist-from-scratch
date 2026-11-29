"""A sequential container with save and load support."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from mnist.numpy_nn.layers import Dense, Layer, ReLU


class Sequential:
    """Runs layers in order. ``backward`` runs them in reverse."""

    def __init__(self, layers: list[Layer]):
        self.layers = layers

    def forward(self, x: np.ndarray, training: bool = True) -> np.ndarray:
        for layer in self.layers:
            x = layer.forward(x, training)
        return x

    def backward(self, grad: np.ndarray) -> np.ndarray:
        for layer in reversed(self.layers):
            grad = layer.backward(grad)
        return grad

    def predict(self, x: np.ndarray, batch_size: int = 2048) -> np.ndarray:
        """Return class predictions, computed in batches to limit memory."""
        out = [
            self.forward(x[i : i + batch_size], training=False).argmax(axis=1)
            for i in range(0, len(x), batch_size)
        ]
        return np.concatenate(out)

    def num_params(self) -> int:
        return sum(p.size for layer in self.layers for p in layer.params().values())

    def state_dict(self) -> dict[str, np.ndarray]:
        return {
            f"{i}.{name}": p
            for i, layer in enumerate(self.layers)
            for name, p in layer.params().items()
        }

    def load_state_dict(self, state: dict[str, np.ndarray]) -> None:
        expected = self.state_dict()
        if set(state) != set(expected):
            raise ValueError(f"keys differ: expected {sorted(expected)}, got {sorted(state)}")
        for key, p in expected.items():
            if state[key].shape != p.shape:
                raise ValueError(f"shape mismatch for {key}: {state[key].shape} vs {p.shape}")
            p[...] = state[key]

    def save(self, path: str | Path) -> None:
        np.savez(path, **self.state_dict())

    def load(self, path: str | Path) -> None:
        with np.load(path) as data:
            self.load_state_dict(dict(data))

    def __call__(self, x: np.ndarray, training: bool = True) -> np.ndarray:
        return self.forward(x, training)


def mlp(
    sizes: list[int],
    rng: np.random.Generator,
    dtype: np.dtype | type = np.float64,
) -> Sequential:
    """Build an MLP that outputs raw logits, e.g. ``mlp([784, 256, 128, 10], rng)``.

    Training uses ``float32`` for speed. Gradient checks use ``float64``.
    """
    if len(sizes) < 2:
        raise ValueError("need at least an input and an output size")
    layers: list[Layer] = []
    for i, (n_in, n_out) in enumerate(zip(sizes[:-1], sizes[1:], strict=True)):
        layers.append(Dense(n_in, n_out, rng, dtype=dtype))
        if i < len(sizes) - 2:
            layers.append(ReLU())
    return Sequential(layers)
