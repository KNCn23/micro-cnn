"""Compare float32 vs INT8 accuracy and report the model size on disk."""
from pathlib import Path

from microcnn.data import load_mnist
from microcnn.model import CNN
from microcnn import quantize as Q
from microcnn import reference as R

ROOT = Path(__file__).resolve().parent.parent


def main():
    xtr, ytr, xte, yte = load_mnist()
    model = CNN().load(ROOT / "models" / "cnn.npz")

    float_acc = model.accuracy(xte, yte)
    qm = Q.quantize(model, xtr[:1024])
    int8_acc = float((R.predict(qm, xte) == yte).mean())

    fp32_bytes = sum(p.size for p in model.params().values()) * 4
    int8_bytes = Q.model_size_bytes(qm)

    print(f"float32 accuracy : {float_acc:.4f}")
    print(f"int8    accuracy : {int8_acc:.4f}")
    print(f"int8 model size  : {int8_bytes:6d} bytes  "
          f"({fp32_bytes / int8_bytes:.1f}x smaller than float32)")


if __name__ == "__main__":
    main()
