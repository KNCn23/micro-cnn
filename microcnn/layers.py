"""From-scratch CNN layers in NumPy — forward and backward passes.

Just enough to train a small convolutional network on MNIST without any
deep-learning framework. Convolutions use the im2col trick so the heavy
lifting stays in a single matrix multiply, which keeps pure-NumPy training
fast enough to run on a laptop CPU.
"""
from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------------- #
# im2col helpers
# --------------------------------------------------------------------------- #
def im2col(x, kh, kw, stride=1):
    """(N, C, H, W) -> (N, out_h*out_w, C*kh*kw) patches."""
    n, c, h, w = x.shape
    out_h = (h - kh) // stride + 1
    out_w = (w - kw) // stride + 1
    cols = np.empty((n, out_h * out_w, c * kh * kw), dtype=x.dtype)
    idx = 0
    for i in range(out_h):
        for j in range(out_w):
            patch = x[:, :, i * stride:i * stride + kh, j * stride:j * stride + kw]
            cols[:, idx, :] = patch.reshape(n, -1)
            idx += 1
    return cols, out_h, out_w


def col2im(cols, x_shape, kh, kw, stride=1):
    """Inverse of im2col, scattering gradients back to input positions."""
    n, c, h, w = x_shape
    out_h = (h - kh) // stride + 1
    out_w = (w - kw) // stride + 1
    dx = np.zeros(x_shape, dtype=cols.dtype)
    idx = 0
    for i in range(out_h):
        for j in range(out_w):
            patch = cols[:, idx, :].reshape(n, c, kh, kw)
            dx[:, :, i * stride:i * stride + kh, j * stride:j * stride + kw] += patch
            idx += 1
    return dx


# --------------------------------------------------------------------------- #
# Layers
# --------------------------------------------------------------------------- #
class Conv2D:
    """Valid (no-pad) convolution, weights (out_c, in_c, kh, kw)."""

    def __init__(self, in_c, out_c, k, stride=1, rng=None):
        rng = rng or np.random.default_rng(0)
        scale = np.sqrt(2.0 / (in_c * k * k))  # He init
        self.w = (rng.standard_normal((out_c, in_c, k, k)) * scale).astype(np.float32)
        self.b = np.zeros(out_c, dtype=np.float32)
        self.k, self.stride = k, stride
        self.dw = self.db = None

    def forward(self, x):
        self.x_shape = x.shape
        cols, oh, ow = im2col(x, self.k, self.k, self.stride)
        self.cols = cols                                   # (N, oh*ow, in_c*k*k)
        wflat = self.w.reshape(self.w.shape[0], -1).T      # (in_c*k*k, out_c)
        out = cols @ wflat + self.b                        # (N, oh*ow, out_c)
        n = x.shape[0]
        self.oh, self.ow = oh, ow
        return out.transpose(0, 2, 1).reshape(n, self.w.shape[0], oh, ow)

    def backward(self, dout, lr):
        n = dout.shape[0]
        oc = self.w.shape[0]
        dout = dout.reshape(n, oc, -1).transpose(0, 2, 1)  # (N, oh*ow, out_c)
        wflat = self.w.reshape(oc, -1).T
        # dout already carries the 1/n from softmax_cross_entropy, so the
        # gradient is summed (not re-averaged) over the batch here.
        self.dw = np.einsum("npk,npo->ok", self.cols, dout).reshape(self.w.shape)
        self.db = dout.sum(axis=(0, 1))
        dcols = dout @ wflat.T                              # (N, oh*ow, in_c*k*k)
        dx = col2im(dcols, self.x_shape, self.k, self.k, self.stride)
        self.w -= lr * self.dw
        self.b -= lr * self.db
        return dx


class ReLU:
    def forward(self, x):
        self.mask = x > 0
        return x * self.mask

    def backward(self, dout, lr):
        return dout * self.mask


class MaxPool2D:
    def __init__(self, size=2, stride=2):
        self.size, self.stride = size, stride

    def forward(self, x):
        n, c, h, w = x.shape
        s, st = self.size, self.stride
        oh, ow = (h - s) // st + 1, (w - s) // st + 1
        out = np.empty((n, c, oh, ow), dtype=x.dtype)
        self.mask = np.zeros_like(x)
        for i in range(oh):
            for j in range(ow):
                hs, ws = i * st, j * st
                region = x[:, :, hs:hs + s, ws:ws + s]
                flat = region.reshape(n, c, -1)
                am = flat.argmax(axis=2)
                out[:, :, i, j] = np.take_along_axis(flat, am[..., None], axis=2)[..., 0]
                # mark the winning position in the mask for the backward pass
                win = np.zeros_like(flat)
                np.put_along_axis(win, am[..., None], 1.0, axis=2)
                self.mask[:, :, hs:hs + s, ws:ws + s] = win.reshape(n, c, s, s)
        self.x_shape = x.shape
        self.oh, self.ow = oh, ow
        return out

    def backward(self, dout, lr):
        s, st = self.size, self.stride
        dx = np.zeros(self.x_shape, dtype=dout.dtype)
        for i in range(self.oh):
            for j in range(self.ow):
                hs, ws = i * st, j * st
                dx[:, :, hs:hs + s, ws:ws + s] += (
                    self.mask[:, :, hs:hs + s, ws:ws + s] * dout[:, :, i, j][:, :, None, None]
                )
        return dx


class Flatten:
    def forward(self, x):
        self.shape = x.shape
        return x.reshape(x.shape[0], -1)

    def backward(self, dout, lr):
        return dout.reshape(self.shape)


class Dense:
    def __init__(self, in_f, out_f, rng=None):
        rng = rng or np.random.default_rng(0)
        scale = np.sqrt(2.0 / in_f)
        self.w = (rng.standard_normal((in_f, out_f)) * scale).astype(np.float32)
        self.b = np.zeros(out_f, dtype=np.float32)

    def forward(self, x):
        self.x = x
        return x @ self.w + self.b

    def backward(self, dout, lr):
        self.dw = self.x.T @ dout
        self.db = dout.sum(axis=0)
        dx = dout @ self.w.T
        self.w -= lr * self.dw
        self.b -= lr * self.db
        return dx


def softmax_cross_entropy(logits, labels):
    """Return (loss, dlogits). labels are integer class indices."""
    z = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(z)
    probs = exp / exp.sum(axis=1, keepdims=True)
    n = logits.shape[0]
    loss = -np.log(probs[np.arange(n), labels] + 1e-9).mean()
    dlogits = probs.copy()
    dlogits[np.arange(n), labels] -= 1
    return loss, dlogits / n
