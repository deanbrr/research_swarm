"""Paired comparison of two dev evaluations from the evaluator's per-deal series files.
Mean difference of unit scores (A minus B), its standard error with decision years as clusters (the gate's way),
and the yearly mean differences. Uses evaluator output only."""
import json
import sys

import numpy as np

LED = "<record>/pool/agent-05/ledger/series/"
PUB = "<problem>/data/public/train.npz"


def load(eid):
    with open(LED + eid + ".json", "r", encoding="utf-8") as f:
        s = json.load(f)
    keys = [k for k in s if k != "unit_ids"]
    vals = None
    for k in ("unit_scores", "scores", "values", "units"):
        if k in s:
            vals = s[k]
            break
    if vals is None:
        raise SystemExit("series keys: %s" % keys)
    return dict(zip(s["unit_ids"], vals)), dict(zip(s["unit_ids"], s["unit_clusters"]))


def main(a, b):
    (A, ca), (B, _) = load(a), load(b)
    year = {u: int(c[1:]) for u, c in ca.items()}
    ids = [u for u in A if u in B]
    diff = np.array([A[u] - B[u] for u in ids])
    yrs = np.array([year[u] for u in ids])
    uy = np.unique(yrs)
    sums = np.array([diff[yrs == y].sum() for y in uy])
    n = len(diff)
    g = len(uy)
    mean = diff.mean()
    # cluster se of the mean from the yearly sums (ratio-style: sums centred on mean * n_y)
    ny = np.array([(yrs == y).sum() for y in uy])
    resid = sums - mean * ny
    se = np.sqrt(g / (g - 1.0) * np.sum(resid ** 2)) / n
    se_iid = diff.std(ddof=1) / np.sqrt(n)
    print("%s minus %s: n=%d mean diff %+.6f | cluster se %.6f (t %.2f) | iid se %.6f | years ahead %d of %d" % (
        a, b, n, mean, se, mean / se if se > 0 else float("nan"), se_iid, int((sums > 0).sum()), g))
    print("   yearly mean diff: " + " ".join("%d:%+.4f" % (y, diff[yrs == y].mean()) for y in uy))


if __name__ == "__main__":
    args = sys.argv[1:]
    for i in range(0, len(args) - 1, 2):
        main(args[i], args[i + 1])
