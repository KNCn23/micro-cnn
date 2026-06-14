"""Pick a random MNIST test image, draw it as ASCII art, and show what the
quantised INT8 model predicts — the same integer path the C engine runs."""
import argparse
from pathlib import Path

import numpy as np

from microcnn.data import load_mnist
from microcnn.model import CNN
from microcnn import quantize as Q
from microcnn import reference as R

ROOT = Path(__file__).resolve().parent.parent
RAMP = " .:-=+*#%@"


def ascii_digit(img28):
    rows = []
    for r in img28:
        rows.append("".join(RAMP[min(int(v * len(RAMP)), len(RAMP) - 1)] for v in r))
    return "\n".join(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=int, default=None, help="test image index")
    args = ap.parse_args()

    xtr, ytr, xte, yte = load_mnist()
    model = CNN().load(ROOT / "models" / "cnn.npz")
    qm = Q.quantize(model, xtr[:1024])

    idx = args.index if args.index is not None else int(np.random.randint(len(xte)))
    img = xte[idx]
    logits = R.forward(qm, img[None])[0]
    pred = int(logits.argmax())

    print(ascii_digit(img[0]))
    print(f"\ntrue label : {int(yte[idx])}")
    print(f"int8 predict: {pred}   {'OK' if pred == yte[idx] else 'MISS'}")
    print("logits:", logits.tolist())


if __name__ == "__main__":
    main()
