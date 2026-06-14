"""The reference float CNN: a small LeNet-style network for MNIST.

    conv(1->8, 3x3)  -> ReLU -> maxpool 2x2
    conv(8->16, 3x3) -> ReLU -> maxpool 2x2
    flatten          -> dense(400 -> 10)

Kept deliberately small so it trains in pure NumPy and fits comfortably on
a microcontroller once quantised to INT8.
"""
from __future__ import annotations

import numpy as np

from .layers import (Conv2D, Dense, Flatten, MaxPool2D, ReLU,
                     softmax_cross_entropy)


class CNN:
    def __init__(self, seed=0):
        rng = np.random.default_rng(seed)
        self.conv1 = Conv2D(1, 8, 3, rng=rng)
        self.relu1 = ReLU()
        self.pool1 = MaxPool2D(2, 2)
        self.conv2 = Conv2D(8, 16, 3, rng=rng)
        self.relu2 = ReLU()
        self.pool2 = MaxPool2D(2, 2)
        self.flat = Flatten()
        self.fc = Dense(16 * 5 * 5, 10, rng=rng)
        self.layers = [self.conv1, self.relu1, self.pool1,
                       self.conv2, self.relu2, self.pool2,
                       self.flat, self.fc]

    def forward(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def backward(self, dlogits, lr):
        for layer in reversed(self.layers):
            dlogits = layer.backward(dlogits, lr)

    def predict(self, x, batch=256):
        out = []
        for i in range(0, len(x), batch):
            out.append(self.forward(x[i:i + batch]).argmax(axis=1))
        return np.concatenate(out)

    def accuracy(self, x, y, batch=256):
        return float((self.predict(x, batch) == y).mean())

    def train(self, xtr, ytr, xte, yte, epochs=4, batch=128, lr=0.05, log=print):
        n = len(xtr)
        rng = np.random.default_rng(1)
        for ep in range(epochs):
            order = rng.permutation(n)
            losses = []
            for i in range(0, n, batch):
                idx = order[i:i + batch]
                logits = self.forward(xtr[idx])
                loss, dl = softmax_cross_entropy(logits, ytr[idx])
                self.backward(dl, lr)
                losses.append(loss)
            acc = self.accuracy(xte, yte)
            log(f"  epoch {ep + 1}/{epochs}  loss {np.mean(losses):.4f}  test_acc {acc:.4f}")
        return self

    # ------- parameter access for quantisation / export ------------------- #
    def params(self):
        return {
            "conv1.w": self.conv1.w, "conv1.b": self.conv1.b,
            "conv2.w": self.conv2.w, "conv2.b": self.conv2.b,
            "fc.w": self.fc.w, "fc.b": self.fc.b,
        }

    def save(self, path):
        np.savez(path, **self.params())

    def load(self, path):
        d = np.load(path)
        self.conv1.w, self.conv1.b = d["conv1.w"], d["conv1.b"]
        self.conv2.w, self.conv2.b = d["conv2.w"], d["conv2.b"]
        self.fc.w, self.fc.b = d["fc.w"], d["fc.b"]
        return self
