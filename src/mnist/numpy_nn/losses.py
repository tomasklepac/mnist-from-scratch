"""Loss functions."""

from __future__ import annotations

import numpy as np


def log_softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))


def softmax(logits: np.ndarray) -> np.ndarray:
    return np.exp(log_softmax(logits))


class CrossEntropyLoss:
    """Mean cross-entropy between ``softmax(logits)`` and integer class labels.

    Softmax and log-loss are fused, so the gradient with respect to the
    logits is the simple and stable ``(softmax(z) - onehot(y)) / N``.
    """

    def __init__(self) -> None:
        self._probs: np.ndarray | None = None
        self._y: np.ndarray | None = None

    def forward(self, logits: np.ndarray, y: np.ndarray) -> float:
        logp = log_softmax(logits)
        self._probs = np.exp(logp)
        self._y = y
        return float(-logp[np.arange(len(y)), y].mean())

    def backward(self) -> np.ndarray:
        if self._probs is None or self._y is None:
            raise RuntimeError("backward() called before forward()")
        grad = self._probs.copy()
        grad[np.arange(len(self._y)), self._y] -= 1.0
        return grad / len(self._y)

    def __call__(self, logits: np.ndarray, y: np.ndarray) -> float:
        return self.forward(logits, y)
