"""Independent CPU control for the PocketVPS routing demo. Run with NumPy."""
import csv
import sys
import numpy as np


def measure(x, w, bits):
    if not 2 <= bits <= 8:
        raise ValueError("expected 2 to 8 bits")
    scale = np.abs(w).max(axis=1, keepdims=True) / (2**(bits - 1) - 1)
    scale[scale == 0] = 1
    approx = np.rint(w / scale) * scale
    ref, test = x @ w.T, x @ approx.T

    def choices(scores):
        # Stable sorting breaks ties in favor of lower expert IDs.
        return np.argsort(-scores, axis=1, kind="stable")[:, :2]

    a, b = choices(ref), choices(test)
    kept = np.all(np.sort(a, axis=1) == np.sort(b, axis=1), axis=1)
    return int(kept.sum()), int((a[:, 0] != b[:, 0]).sum()), float(np.abs(ref - test).mean())


if __name__ == "__main__":
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["seed", "bits", "inputs", "same_top2_set", "changed_top1", "score_mae"])
    for seed in range(40, 45):
        rng = np.random.default_rng(seed)
        x = rng.standard_normal((4096, 512), dtype=np.float32)
        w = rng.standard_normal((64, 512), dtype=np.float32)
        for bits in (2, 3, 4, 5, 6, 7, 8):
            kept, changed, mae = measure(x, w, bits)
            writer.writerow([seed, bits, len(x), kept, changed, f"{mae:.6f}"])

