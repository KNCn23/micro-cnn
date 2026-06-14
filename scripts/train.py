"""Train the float CNN on MNIST and save its weights to models/cnn.npz."""
import argparse
import time
from pathlib import Path

from microcnn.data import load_mnist
from microcnn.model import CNN

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--train-limit", type=int, default=None,
                    help="cap training samples (default: full 60k)")
    args = ap.parse_args()

    print("Loading MNIST ...")
    xtr, ytr, xte, yte = load_mnist(train_limit=args.train_limit)
    print(f"  train {xtr.shape[0]}  test {xte.shape[0]}")

    model = CNN()
    t0 = time.time()
    model.train(xtr, ytr, xte, yte, epochs=args.epochs, batch=args.batch, lr=args.lr)
    print(f"trained in {time.time() - t0:.1f}s")
    print(f"final float32 test accuracy: {model.accuracy(xte, yte):.4f}")

    (ROOT / "models").mkdir(exist_ok=True)
    out = ROOT / "models" / "cnn.npz"
    model.save(out)
    print(f"saved weights -> {out}")


if __name__ == "__main__":
    main()
