"""Quantise the trained model and write the C headers under c/."""
from pathlib import Path

from microcnn.data import load_mnist
from microcnn.model import CNN
from microcnn import quantize as Q
from microcnn import export as E

ROOT = Path(__file__).resolve().parent.parent


def main():
    xtr, ytr, xte, yte = load_mnist()
    model = CNN().load(ROOT / "models" / "cnn.npz")
    qm = Q.quantize(model, xtr[:1024])

    model_h = ROOT / "c" / "model_data.h"
    test_h = ROOT / "c" / "test_data.h"
    E.export_model(qm, model_h)
    E.export_tests(qm, xte, yte, test_h, n=20)

    print(f"wrote {model_h}  ({Q.model_size_bytes(qm)} bytes of weights)")
    print(f"wrote {test_h}   (20 reference samples)")


if __name__ == "__main__":
    main()
