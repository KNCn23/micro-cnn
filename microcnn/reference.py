"""Integer-only INT8 inference in NumPy — the bit-exact reference.

Every operation here uses the same integer recipe the C engine uses, down
to the rounding in the fixed-point requantisation. The C output is checked
against this module, so if they ever disagree it is a real bug.
"""
from __future__ import annotations

import numpy as np

from .layers import im2col
from .quantize import QMAX, QMIN, QuantModel


# --------------------------------------------------------------------------- #
# Fixed-point helpers (mirror gemmlowp; identical to the C versions)
# --------------------------------------------------------------------------- #
def _sat_round_doubling_high_mul(a, b):
    """round(a * b / 2^31) for int32 a, scalar int32 b, saturating."""
    a = a.astype(np.int64)
    ab = a * np.int64(b)
    nudge = np.where(ab >= 0, np.int64(1 << 30), np.int64(1 - (1 << 30)))
    q = ab + nudge
    # C integer division truncates toward zero; emulate with magnitude shift.
    res = np.sign(q) * (np.abs(q) >> 31)
    # saturate the lone overflow case (INT32_MIN * INT32_MIN)
    res = np.clip(res, -(1 << 31), (1 << 31) - 1)
    return res.astype(np.int64)


def _rounding_divide_by_pot(x, exp):
    """Round-to-nearest divide by 2^exp for int32 x (exp >= 0)."""
    if exp == 0:
        return x.astype(np.int32)
    x = x.astype(np.int64)
    mask = (np.int64(1) << exp) - 1
    remainder = x & mask
    threshold = (mask >> 1) + np.where(x < 0, np.int64(1), np.int64(0))
    result = (x >> exp) + np.where(remainder > threshold, np.int64(1), np.int64(0))
    return result.astype(np.int32)


def _requantize(acc, m0, shift, out_zp):
    """acc (int32) * (m0/2^31 * 2^shift) + out_zp, then clamp to int8."""
    left = max(shift, 0)
    right = max(-shift, 0)
    x = acc.astype(np.int64) << left
    high = _sat_round_doubling_high_mul(x, m0)
    out = _rounding_divide_by_pot(high.astype(np.int32), right)
    out = out.astype(np.int32) + out_zp
    return np.clip(out, QMIN, QMAX).astype(np.int32)


# --------------------------------------------------------------------------- #
# Quantised layers
# --------------------------------------------------------------------------- #
def conv2d_int8(qx, layer):
    """qx: (N, C, H, W) int32 (int8 range). Returns (N, OC, OH, OW) int32."""
    cols, oh, ow = im2col(qx.astype(np.int32), layer.qw.shape[2], layer.qw.shape[3])
    cols = cols.astype(np.int64) - np.int64(layer.in_zp)         # centre input
    wflat = layer.qw.reshape(layer.qw.shape[0], -1).astype(np.int64).T
    acc = cols @ wflat + layer.bias_q.astype(np.int64)           # (N, oh*ow, oc)
    acc = acc.astype(np.int32)
    qo = _requantize(acc, layer.m0, layer.shift, layer.out_zp)
    n = qx.shape[0]
    return qo.transpose(0, 2, 1).reshape(n, layer.qw.shape[0], oh, ow)


def maxpool_int8(qx, size=2, stride=2):
    n, c, h, w = qx.shape
    oh, ow = (h - size) // stride + 1, (w - size) // stride + 1
    out = np.empty((n, c, oh, ow), dtype=np.int32)
    for i in range(oh):
        for j in range(ow):
            region = qx[:, :, i * stride:i * stride + size, j * stride:j * stride + size]
            out[:, :, i, j] = region.reshape(n, c, -1).max(axis=2)
    return out


def dense_int8(qx, layer):
    flat = qx.reshape(qx.shape[0], -1).astype(np.int64) - np.int64(layer.in_zp)
    acc = flat @ layer.qw.astype(np.int64) + layer.bias_q.astype(np.int64)
    acc = acc.astype(np.int32)
    return _requantize(acc, layer.m0, layer.shift, layer.out_zp)


def forward(qm: QuantModel, x_float):
    """Quantise the input, run the integer pipeline, return logits (int8)."""
    qx = np.clip(np.round(x_float / qm.in_scale) + qm.in_zp, QMIN, QMAX).astype(np.int32)
    h = conv2d_int8(qx, qm.conv1)
    h = maxpool_int8(h)
    h = conv2d_int8(h, qm.conv2)
    h = maxpool_int8(h)
    logits = dense_int8(h, qm.fc)
    return logits


def predict(qm: QuantModel, x_float, batch=256):
    out = []
    for i in range(0, len(x_float), batch):
        out.append(forward(qm, x_float[i:i + batch]).argmax(axis=1))
    return np.concatenate(out)
