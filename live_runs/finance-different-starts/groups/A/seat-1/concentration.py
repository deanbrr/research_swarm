"""Seat A.1, stage r1e2: how concentrated is the linear (z-score) book next to the rank book, on the public dev data?

Not a score.  Weights only: each candidate file's positions() is called day by day on the public dev file
(as CANDIDATE.md describes), the evaluator's normalisation of PROBLEM.md is applied (subtract the mean, cap
gross at 1), and the sizes of the weights are described.  No return enters this file's output.

  uv run --no-project --python 3.12 --with numpy --with scipy python concentration.py > out/s2_concentration.txt
"""

import pathlib

import numpy as np

import replica as R

HERE = pathlib.Path(__file__).resolve().parent
FILES = [
    ("rank of raw f03 (the incumbent)", HERE.parent.parent.parent / "candidates" / "ed42f8a4f1e8" / "strategy.py"),
    ("rank on EMA(f03), half-life 3 (E000032)", HERE / "cand" / "ema_f03_h3.py"),
    ("linear on raw f03 (E000053)", HERE / "cand" / "z_f03_raw.py"),
    ("linear on EMA(f03), half-life 3 (E000054, the finalist)", HERE / "cand" / "zema_f03_h3.py"),
]


def weights(path, feats, rets):
    mod = R.load_module(path, "c_" + path.stem)
    W = np.empty(feats.shape[:2])
    for t in range(feats.shape[0]):
        W[t] = R.normalise(mod.positions(feats[: t + 1], rets[:t]))
    return W


def main():
    feats, rets = R.load_data()
    x = feats[:, :, 3].astype(np.float64)
    z = (x - x.mean(axis=1, keepdims=True)) / x.std(axis=1, keepdims=True)
    print("Seat A.1, stage r1e2. Weight concentration on the public dev data (1500 days, 40 assets). Not a score:")
    print("no return is used. Weights after the evaluator's normalisation (mean removed, gross capped at 1).")
    print(f"f03 on dev: largest |within-day z-score| over all 60000 cells = {np.abs(z).max():.3f}; "
          f"cells with |z| above 3: {int((np.abs(z) > 3).sum())}; above 3.5: {int((np.abs(z) > 3.5).sum())}; above 4: {int((np.abs(z) > 4).sum())}")
    print()
    for label, path in FILES:
        W = weights(path, feats, rets)
        a = np.abs(W)
        top1 = a.max(axis=1)
        top4 = np.sort(a, axis=1)[:, -4:].sum(axis=1)
        gross = a.sum(axis=1)
        eff = 1.0 / (W ** 2).sum(axis=1)          # 1 / sum of squared weights at gross 1: an effective number of names
        print(f"{label}:")
        print(f"  largest_abs_weight_per_day: mean={top1.mean():.4f} median={np.median(top1):.4f} "
              f"p99={np.quantile(top1, 0.99):.4f} max={top1.max():.4f}")
        print(f"  sum_of_4_largest_abs_weights_per_day: mean={top4.mean():.4f} p99={np.quantile(top4, 0.99):.4f} max={top4.max():.4f}")
        print(f"  inverse_sum_of_squared_weights_per_day: mean={eff.mean():.2f} min={eff.min():.2f}")
        print(f"  gross_exposure_per_day: min={gross.min():.6f} max={gross.max():.6f}")
    print()
    print("What a single extreme value would do to one day's linear book (arithmetic on the weight formula, no data):")
    print("39 assets with values at the 39 standard normal quantiles (i - 0.5) / 39 and one asset at k standard deviations;")
    print("weight of that asset after demeaning and scaling to gross 1.")
    from scipy.stats import norm
    base = norm.ppf((np.arange(39) + 0.5) / 39)
    for k in (2.0, 3.0, 4.0, 6.0, 10.0, 20.0):
        v = np.append(base, k)
        w = v - v.mean()
        w = w / np.abs(w).sum()
        print(f"  k={k:>4.1f}: weight_of_extreme_asset={w[-1]:.4f}  (rank book: 0.0488 whatever k)")


if __name__ == "__main__":
    main()
