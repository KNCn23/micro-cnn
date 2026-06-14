"""Per-layer cost breakdown: parameters, MACs and activation memory.

A quick sanity check that the network really is microcontroller-sized."""
from microcnn.model import CNN  # noqa: F401  (kept for symmetry / future use)

LAYERS = [
    # name, params, macs, out_bytes (int8 activation)
    ("conv1 (1->8, 3x3)",   8 * 1 * 9 + 8,      8 * 26 * 26 * 1 * 9,   8 * 26 * 26),
    ("maxpool 2x2",         0,                   0,                     8 * 13 * 13),
    ("conv2 (8->16, 3x3)",  16 * 8 * 9 + 16,    16 * 11 * 11 * 8 * 9,  16 * 11 * 11),
    ("maxpool 2x2",         0,                   0,                     16 * 5 * 5),
    ("dense (400->10)",     400 * 10 + 10,       400 * 10,              10),
]


def main():
    print(f"{'layer':<22}{'params':>10}{'MACs':>12}{'act (B)':>10}")
    print("-" * 54)
    tp = tm = 0
    for name, p, m, a in LAYERS:
        print(f"{name:<22}{p:>10,}{m:>12,}{a:>10,}")
        tp += p
        tm += m
    print("-" * 54)
    print(f"{'total':<22}{tp:>10,}{tm:>12,}")
    print(f"\nint8 weights : {tp - 10 - 16 - 8:,} approx  "
          f"(see scripts/evaluate.py for the exact byte count)")
    print(f"peak activation buffer: {8 * 26 * 26:,} bytes")


if __name__ == "__main__":
    main()
