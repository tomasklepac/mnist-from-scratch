"""Download, verify and load the MNIST dataset.

The four original IDX files are downloaded once, checked against known
SHA-256 hashes, parsed and cached as a single compressed ``.npz`` file.
Images are stored as ``uint8`` and converted to ``float32`` in [0, 1]
on load.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import struct
import sys
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DEFAULT_DATA_DIR = Path("data")
CACHE_NAME = "mnist.npz"

MIRRORS = (
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
)

FILES = {
    "train_images": (
        "train-images-idx3-ubyte.gz",
        "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",
    ),
    "train_labels": (
        "train-labels-idx1-ubyte.gz",
        "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c",
    ),
    "test_images": (
        "t10k-images-idx3-ubyte.gz",
        "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
    ),
    "test_labels": (
        "t10k-labels-idx1-ubyte.gz",
        "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6",
    ),
}

IDX_IMAGES_MAGIC = 2051
IDX_LABELS_MAGIC = 2049


@dataclass(frozen=True)
class MNIST:
    """Train and test splits. Images are ``(N, 784)`` float32 in [0, 1]."""

    x_train: np.ndarray
    y_train: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_idx_images(raw: bytes) -> np.ndarray:
    if len(raw) < 16:
        raise ValueError("file too short for an IDX image header")
    magic, n, rows, cols = struct.unpack(">IIII", raw[:16])
    if magic != IDX_IMAGES_MAGIC:
        raise ValueError(f"not an IDX image file (magic {magic})")
    data = np.frombuffer(raw, dtype=np.uint8, offset=16)
    if data.size != n * rows * cols:
        raise ValueError(f"expected {n * rows * cols} pixels, got {data.size}")
    return data.reshape(n, rows, cols)


def parse_idx_labels(raw: bytes) -> np.ndarray:
    if len(raw) < 8:
        raise ValueError("file too short for an IDX label header")
    magic, n = struct.unpack(">II", raw[:8])
    if magic != IDX_LABELS_MAGIC:
        raise ValueError(f"not an IDX label file (magic {magic})")
    data = np.frombuffer(raw, dtype=np.uint8, offset=8)
    if data.size != n:
        raise ValueError(f"expected {n} labels, got {data.size}")
    return data


def _download(filename: str, expected_sha256: str, dest: Path, retries: int = 3) -> Path:
    path = dest / filename
    if path.exists() and sha256(path) == expected_sha256:
        return path
    errors = []
    for mirror in MIRRORS:
        for attempt in range(1, retries + 1):
            try:
                print(f"Downloading {mirror}{filename}", file=sys.stderr)
                tmp = path.with_suffix(path.suffix + ".part")
                urllib.request.urlretrieve(mirror + filename, tmp)
                digest = sha256(tmp)
                if digest != expected_sha256:
                    tmp.unlink()
                    raise ValueError(f"checksum mismatch for {filename}: {digest}")
                tmp.replace(path)
                return path
            except Exception as exc:  # network errors and checksum mismatches
                errors.append(f"{mirror} (attempt {attempt}): {exc}")
                time.sleep(attempt)
    raise RuntimeError(f"could not download {filename}:\n" + "\n".join(errors))


def download(data_dir: str | Path = DEFAULT_DATA_DIR, keep_raw: bool = False) -> Path:
    """Download MNIST into ``data_dir`` and build the ``.npz`` cache.

    Returns the cache path. Does nothing if the cache already exists.
    """
    data_dir = Path(data_dir)
    cache = data_dir / CACHE_NAME
    if cache.exists():
        return cache
    raw_dir = data_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    arrays = {}
    for key, (filename, digest) in FILES.items():
        path = _download(filename, digest, raw_dir)
        raw = gzip.decompress(path.read_bytes())
        arrays[key] = parse_idx_images(raw) if key.endswith("images") else parse_idx_labels(raw)

    tmp = cache.with_name(cache.name + ".part.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(cache)

    if not keep_raw:
        for filename, _ in FILES.values():
            (raw_dir / filename).unlink(missing_ok=True)
        if not any(raw_dir.iterdir()):
            raw_dir.rmdir()
    return cache


def load(data_dir: str | Path = DEFAULT_DATA_DIR, download_if_missing: bool = True) -> MNIST:
    """Load MNIST with flattened images scaled to [0, 1]."""
    cache = Path(data_dir) / CACHE_NAME
    if not cache.exists():
        if not download_if_missing:
            raise FileNotFoundError(f"{cache} not found, run `mnist-download` first")
        download(data_dir)
    with np.load(cache) as d:

        def images(a: np.ndarray) -> np.ndarray:
            return a.reshape(len(a), -1).astype(np.float32) / 255.0

        return MNIST(
            x_train=images(d["train_images"]),
            y_train=d["train_labels"].astype(np.int64),
            x_test=images(d["test_images"]),
            y_test=d["test_labels"].astype(np.int64),
        )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Download and cache the MNIST dataset.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--keep-raw", action="store_true", help="keep the original .gz files")
    args = parser.parse_args(argv)

    cache = download(args.data_dir, keep_raw=args.keep_raw)
    data = load(args.data_dir)
    print(f"{cache}: train {data.x_train.shape}, test {data.x_test.shape}")


if __name__ == "__main__":
    main()
