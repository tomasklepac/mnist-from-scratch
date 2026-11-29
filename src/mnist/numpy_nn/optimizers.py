"""Gradient-based optimisers that update parameters in place."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from mnist.numpy_nn.layers import Layer


class Optimizer:
    """Base class. Reads ``params()`` and ``grads()`` from every layer."""

    def __init__(self, layers: list[Layer], lr: float, weight_decay: float = 0.0):
        if lr <= 0:
            raise ValueError("lr must be positive")
        self.layers = layers
        self.lr = lr
        self.weight_decay = weight_decay

    def _pairs(self) -> Iterator[tuple[tuple[int, str], np.ndarray, np.ndarray]]:
        for i, layer in enumerate(self.layers):
            grads = layer.grads()
            for name, p in layer.params().items():
                yield (i, name), p, grads[name]

    def step(self) -> None:
        raise NotImplementedError


class SGD(Optimizer):
    """Stochastic gradient descent with optional momentum.

    ``v = momentum * v + g`` and ``p = p - lr * v``. Weight decay is L2:
    it adds ``weight_decay * p`` to the gradient.
    """

    def __init__(
        self,
        layers: list[Layer],
        lr: float = 0.1,
        momentum: float = 0.0,
        weight_decay: float = 0.0,
    ):
        super().__init__(layers, lr, weight_decay)
        self.momentum = momentum
        self._velocity: dict[tuple[int, str], np.ndarray] = {}

    def step(self) -> None:
        for key, p, g in self._pairs():
            if self.weight_decay:
                g = g + self.weight_decay * p
            if self.momentum:
                v = self._velocity.setdefault(key, np.zeros_like(p))
                v *= self.momentum
                v += g
                g = v
            p -= self.lr * g


class Adam(Optimizer):
    """Adam (Kingma and Ba, 2015) with bias correction.

    ``weight_decay`` is decoupled as in AdamW (Loshchilov and Hutter, 2019):
    the weights shrink directly and the decay does not pass through the
    adaptive scaling.
    """

    def __init__(
        self,
        layers: list[Layer],
        lr: float = 1e-3,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ):
        super().__init__(layers, lr, weight_decay)
        self.beta1, self.beta2, self.eps = beta1, beta2, eps
        self.t = 0
        self._m: dict[tuple[int, str], np.ndarray] = {}
        self._v: dict[tuple[int, str], np.ndarray] = {}

    def step(self) -> None:
        self.t += 1
        bc1 = 1.0 - self.beta1**self.t
        bc2 = 1.0 - self.beta2**self.t
        for key, p, g in self._pairs():
            m = self._m.setdefault(key, np.zeros_like(p))
            v = self._v.setdefault(key, np.zeros_like(p))
            m *= self.beta1
            m += (1.0 - self.beta1) * g
            v *= self.beta2
            v += (1.0 - self.beta2) * g * g
            if self.weight_decay:
                p -= self.lr * self.weight_decay * p
            p -= self.lr * (m / bc1) / (np.sqrt(v / bc2) + self.eps)
