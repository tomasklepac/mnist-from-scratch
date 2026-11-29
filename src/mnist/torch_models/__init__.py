"""PyTorch baselines: the same MLP as the NumPy model, and a small CNN."""

from mnist.torch_models.models import CNN, MLP, build_model

__all__ = ["CNN", "MLP", "build_model"]
