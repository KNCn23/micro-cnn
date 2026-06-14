"""MNIST loader — downloads the IDX files once and parses them with the
standard library only (gzip + struct), then hands back NumPy arrays.

No torchvision, no keras: keeping the dependency surface to NumPy alone,
the same philosophy as the C side having no dependencies beyond C99.
"""
from __future__ import annotations

import gzip
import struct
import urllib.request
from pathlib import Path

import numpy as np

# Google's CVDF mirror is far more reliable than the original LeCun host.
BASE_URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"
FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def _download(name: str) -> Path:
    DATA_DIR.mkdir(exist_ok=True)
    path = DATA_DIR / name
    if not path.exists():
        url = BASE_URL + name
        print(f"  downloading {name} ...")
        urllib.request.urlretrieve(url, path)
    return path


def _read_images(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        magic, count, rows, cols = struct.unpack(">IIII", f.read(16))
        assert magic == 2051, f"bad image magic {magic}"
        buf = f.read(count * rows * cols)
    data = np.frombuffer(buf, dtype=np.uint8).astype(np.float32)
    return data.reshape(count, 1, rows, cols) / 255.0


def _read_labels(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        magic, count = struct.unpack(">II", f.read(8))
        assert magic == 2049, f"bad label magic {magic}"
        buf = f.read(count)
    return np.frombuffer(buf, dtype=np.uint8).astype(np.int64)


def load_mnist(train_limit: int | None = None, test_limit: int | None = None):
    """Return (x_train, y_train, x_test, y_test).

    Images are float32 in [0, 1] with shape (N, 1, 28, 28); labels are int64.
    Optional limits keep training fast for a from-scratch NumPy CNN.
    """
    xtr = _read_images(_download(FILES["train_images"]))
    ytr = _read_labels(_download(FILES["train_labels"]))
    xte = _read_images(_download(FILES["test_images"]))
    yte = _read_labels(_download(FILES["test_labels"]))

    if train_limit:
        xtr, ytr = xtr[:train_limit], ytr[:train_limit]
    if test_limit:
        xte, yte = xte[:test_limit], yte[:test_limit]
    return xtr, ytr, xte, yte


if __name__ == "__main__":
    xtr, ytr, xte, yte = load_mnist()
    print("train:", xtr.shape, ytr.shape)
    print("test :", xte.shape, yte.shape)
    print("pixel range:", float(xtr.min()), "to", float(xtr.max()))
