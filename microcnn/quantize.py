"""Post-training INT8 quantisation, TFLite-style.

  * weights      : symmetric per-tensor int8   (zero-point = 0)
  * activations  : asymmetric per-tensor int8  (scale + zero-point)
  * accumulation : int32
  * requantise   : fixed-point multiply + rounding shift (integer only)

The exact same integer recipe is implemented in `reference.py` (NumPy) and
in `c/micro_cnn.c` (C), so all three agree bit-for-bit.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

QMIN, QMAX = -128, 127


# --------------------------------------------------------------------------- #
# Fixed-point multiplier (gemmlowp / TFLite reference math)
# --------------------------------------------------------------------------- #
def quantize_multiplier(m: float):
    """Express a positive real multiplier m as (int32 m0, int shift).

    Reconstructed value: m ≈ m0 / 2^31 * 2^shift.
    """
    if m == 0.0:
        return 0, 0
    significand, exponent = math.frexp(m)          # m = significand * 2^exponent
    q = int(round(significand * (1 << 31)))
    if q == (1 << 31):                             # rare rounding overflow
        q //= 2
        exponent += 1
    assert q <= (1 << 31)
    return q, exponent


def quantize_tensor(x, symmetric: bool):
    """Compute (scale, zero_point) for a tensor given its observed range."""
    if symmetric:
        m = float(np.abs(x).max())
        scale = m / 127.0 if m > 0 else 1.0
        return scale, 0
    lo, hi = float(x.min()), float(x.max())
    lo, hi = min(lo, 0.0), max(hi, 0.0)            # range must include 0
    scale = (hi - lo) / (QMAX - QMIN) if hi > lo else 1.0
    zp = int(round(QMIN - lo / scale))
    zp = max(QMIN, min(QMAX, zp))
    return scale, zp


def quant(x, scale, zp):
    q = np.round(x / scale) + zp
    return np.clip(q, QMIN, QMAX).astype(np.int32)


# --------------------------------------------------------------------------- #
# Quantised model container
# --------------------------------------------------------------------------- #
@dataclass
class QLayer:
    name: str
    qw: np.ndarray          # int8 weights
    bias_q: np.ndarray      # int32 bias (in units of s_in * s_w)
    in_scale: float
    in_zp: int
    out_scale: float
    out_zp: int
    w_scale: float
    m0: int = 0             # fixed-point multiplier
    shift: int = 0
    relu: bool = False

    def finalize(self):
        self.m0, self.shift = quantize_multiplier(self.in_scale * self.w_scale / self.out_scale)


@dataclass
class QuantModel:
    conv1: QLayer
    conv2: QLayer
    fc: QLayer
    in_scale: float
    in_zp: int
    meta: dict = field(default_factory=dict)


def _ranges(model, x):
    """Run the float model and capture the activation tensors that sit on
    INT8 boundaries: the input, the two post-ReLU conv outputs, and the
    final logits. (Pooling and flatten preserve the scale of their input,
    so they need no separate calibration.)"""
    a0 = x
    z1 = model.relu1.forward(model.conv1.forward(a0))     # post-relu conv1
    p1 = model.pool1.forward(z1)
    z2 = model.relu2.forward(model.conv2.forward(p1))     # post-relu conv2
    p2 = model.pool2.forward(z2)
    logits = model.fc.forward(model.flat.forward(p2))
    return a0, z1, z2, logits


def quantize(model, calib_x) -> QuantModel:
    """Quantise a trained float CNN using a small calibration batch."""
    a0, z1, z2, logits = _ranges(model, calib_x)

    s_in, z_in = quantize_tensor(a0, symmetric=False)
    s1, zp1 = quantize_tensor(z1, symmetric=False)
    s2, zp2 = quantize_tensor(z2, symmetric=False)
    s_out, zp_out = quantize_tensor(logits, symmetric=False)

    def make(name, w, b, in_s, in_zp, out_s, out_zp, relu):
        sw, _ = quantize_tensor(w, symmetric=True)
        qw = quant(w, sw, 0).astype(np.int32)
        bias_q = np.round(b / (in_s * sw)).astype(np.int32)
        ql = QLayer(name, qw, bias_q, in_s, in_zp, out_s, out_zp, sw, relu=relu)
        ql.finalize()
        return ql

    conv1 = make("conv1", model.conv1.w, model.conv1.b, s_in, z_in, s1, zp1, relu=True)
    conv2 = make("conv2", model.conv2.w, model.conv2.b, s1, zp1, s2, zp2, relu=True)
    fc = make("fc", model.fc.w, model.fc.b, s2, zp2, s_out, zp_out, relu=False)

    return QuantModel(conv1, conv2, fc, s_in, z_in,
                      meta={"s_in": s_in, "z_in": z_in,
                            "s1": s1, "zp1": zp1, "s2": s2, "zp2": zp2,
                            "s_out": s_out, "zp_out": zp_out})


def model_size_bytes(qm: QuantModel) -> int:
    total = 0
    for layer in (qm.conv1, qm.conv2, qm.fc):
        total += layer.qw.size            # int8 weights
        total += layer.bias_q.size * 4    # int32 bias
    return total
