"""Model definitions. Both models take ``(N, 1, 28, 28)`` float input in [0, 1]
and return raw logits of shape ``(N, 10)``.
"""

from __future__ import annotations

import math

import torch
from torch import nn


class MLP(nn.Module):
    """Same architecture and initialisation as the NumPy ``mlp()``."""

    def __init__(self, hidden: list[int], num_classes: int = 10):
        super().__init__()
        sizes = [28 * 28, *hidden, num_classes]
        layers: list[nn.Module] = [nn.Flatten()]
        for i, (n_in, n_out) in enumerate(zip(sizes[:-1], sizes[1:], strict=True)):
            linear = nn.Linear(n_in, n_out)
            nn.init.normal_(linear.weight, 0.0, math.sqrt(2.0 / n_in))
            nn.init.zeros_(linear.bias)
            layers.append(linear)
            if i < len(sizes) - 2:
                layers.append(nn.ReLU())
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CNN(nn.Module):
    """Two conv blocks and a small classifier head.

    ``28x28 -> conv 3x3 (c1) -> pool -> 14x14 -> conv 3x3 (c2) -> pool -> 7x7 -> dense -> 10``
    """

    def __init__(
        self, channels: tuple[int, int] = (32, 64), hidden: int = 128, dropout: float = 0.25
    ):
        super().__init__()
        c1, c2 = channels
        self.features = nn.Sequential(
            nn.Conv2d(1, c1, kernel_size=3, padding=1),
            nn.BatchNorm2d(c1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(c1, c2, kernel_size=3, padding=1),
            nn.BatchNorm2d(c2),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(c2 * 7 * 7, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def build_model(kind: str, hidden: list[int], channels: list[int], dropout: float) -> nn.Module:
    if kind == "mlp":
        return MLP(hidden)
    if kind == "cnn":
        return CNN(tuple(channels), hidden[0], dropout)
    raise ValueError(f"unknown model: {kind}")


def num_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
