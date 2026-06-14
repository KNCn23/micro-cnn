"""End-to-end checks for the quantisation pipeline.

Run with:  pytest -q
(The C engine's bit-exactness is verified separately by `cd c && make check`.)
"""
import math
from pathlib import Path

import numpy as np
import pytest

from microcnn.data import load_mnist
from microcnn.model import CNN
from microcnn import quantize as Q
from microcnn import reference as R

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "models" / "cnn.npz"


def test_quantize_multiplier_roundtrip():
    for m in [0.0009, 0.05, 0.5, 0.999, 0.123456]:
        m0, shift = Q.quantize_multiplier(m)
        recon = m0 / (1 << 31) * (2.0 ** shift)
        assert abs(recon - m) / m < 1e-6


def test_requantize_matches_reference_helpers():
    acc = np.array([0, 1000, -1000, 32000, -32000], dtype=np.int32)
    m0, shift = Q.quantize_multiplier(0.0123)
    out = R._requantize(acc, m0, shift, out_zp=-5)
    assert out.dtype == np.int32
    assert out.min() >= -128 and out.max() <= 127


def test_zero_point_in_range():
    x = np.random.default_rng(0).standard_normal(1000).astype(np.float32)
    scale, zp = Q.quantize_tensor(x, symmetric=False)
    assert -128 <= zp <= 127
    assert scale > 0


@pytest.mark.skipif(not MODEL.exists(), reason="run scripts/train.py first")
def test_int8_tracks_float_accuracy():
    xtr, ytr, xte, yte = load_mnist(test_limit=2000)
    model = CNN().load(MODEL)
    float_acc = model.accuracy(xte, yte)
    qm = Q.quantize(model, xtr[:512])
    int8_acc = float((R.predict(qm, xte) == yte).mean())
    assert float_acc > 0.95
    assert int8_acc >= float_acc - 0.01      # quantisation loses < 1 point


@pytest.mark.skipif(not MODEL.exists(), reason="run scripts/train.py first")
def test_model_fits_microcontroller():
    xtr, *_ = load_mnist(train_limit=512)
    qm = Q.quantize(CNN().load(MODEL), xtr[:512])
    assert Q.model_size_bytes(qm) < 8 * 1024     # under 8 KB of weights
