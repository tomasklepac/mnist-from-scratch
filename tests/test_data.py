import struct

import numpy as np
import pytest

from mnist import data


def _idx_images(n: int, rows: int = 28, cols: int = 28) -> bytes:
    header = struct.pack(">IIII", data.IDX_IMAGES_MAGIC, n, rows, cols)
    return header + np.arange(n * rows * cols, dtype=np.uint8).tobytes()


def _idx_labels(labels: list[int]) -> bytes:
    return struct.pack(">II", data.IDX_LABELS_MAGIC, len(labels)) + bytes(labels)


def test_parse_idx_images_shape():
    images = data.parse_idx_images(_idx_images(3))
    assert images.shape == (3, 28, 28)
    assert images.dtype == np.uint8


def test_parse_idx_labels_values():
    labels = data.parse_idx_labels(_idx_labels([7, 2, 1]))
    np.testing.assert_array_equal(labels, [7, 2, 1])


def test_parse_rejects_wrong_magic():
    with pytest.raises(ValueError, match="magic"):
        data.parse_idx_images(_idx_labels(list(range(10))))
    with pytest.raises(ValueError, match="magic"):
        data.parse_idx_labels(_idx_images(1))


def test_parse_rejects_short_header():
    with pytest.raises(ValueError, match="too short"):
        data.parse_idx_images(b"\x00" * 10)


def test_parse_rejects_truncated_file():
    with pytest.raises(ValueError, match="expected"):
        data.parse_idx_images(_idx_images(2)[:-10])


def test_load_scales_and_flattens(tmp_path):
    rng = np.random.default_rng(0)
    np.savez(
        tmp_path / data.CACHE_NAME,
        train_images=rng.integers(0, 256, (5, 28, 28), dtype=np.uint8),
        train_labels=np.array([0, 1, 2, 3, 4], dtype=np.uint8),
        test_images=np.full((2, 28, 28), 255, dtype=np.uint8),
        test_labels=np.array([5, 6], dtype=np.uint8),
    )
    mnist = data.load(tmp_path, download_if_missing=False)
    assert mnist.x_train.shape == (5, 784)
    assert mnist.x_train.dtype == np.float32
    assert 0.0 <= mnist.x_train.min() and mnist.x_train.max() <= 1.0
    np.testing.assert_array_equal(mnist.x_test, 1.0)
    assert mnist.y_test.dtype == np.int64


def test_load_without_cache_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        data.load(tmp_path, download_if_missing=False)
