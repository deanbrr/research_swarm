"""Leakage tests of candidate 67efb38bd4ae (claim M000091), part 3: was the f07*f10 leg only
findable with the whole dev sample? Seat skeptic.leakage.M000091.

The scout found the product f07*f10 by scanning the 66 pair products and the 12 squares of the
features against the label over all 1500 dev days (M000006). The candidate hard-codes that choice,
so its dev score is in-sample for it. This script repeats the scan using only days 0..d-1, for a
series of cut days d: at each cut, the t-value of the mean daily cross-sectional Spearman IC of
every one of the 78 terms with the label, the rank of f07*f10 among them by |t|, and the best other
term. A dependence measure on dev data; no trading rule is scored.

Usage: python -I leak_tests3.py <train.npz>
"""
import sys

import numpy as np


def ranks(a):
    """Row-wise ranks (0..n-1); ties are broken by position, which is harmless for continuous data."""
    order = np.argsort(a, axis=1, kind="stable")
    r = np.empty_like(order)
    rows = np.arange(a.shape[0])[:, None]
    r[rows, order] = np.arange(a.shape[1])[None, :]
    return r.astype(np.float64)


def daily_ic(x, yr):
    xr = ranks(x)
    xr = xr - xr.mean(axis=1, keepdims=True)
    return (xr * yr).sum(axis=1) / np.sqrt((xr * xr).sum(axis=1) * (yr * yr).sum(axis=1))


def main():
    z = np.load(sys.argv[1])
    F = z["features"].astype(np.float64)
    R = z["fwd_returns"].astype(np.float64)
    T, n, k = F.shape
    yr = ranks(R)
    yr = yr - yr.mean(axis=1, keepdims=True)
    names, ics = [], []
    for i in range(k):
        for j in range(i, k):
            names.append("f%02d*f%02d" % (i, j) if i != j else "f%02d^2" % i)
            ics.append(daily_ic(F[:, :, i] * F[:, :, j], yr))
    ics = np.asarray(ics)                       # [78, T]
    target = names.index("f07*f10")
    print("T13 scan of %d terms (66 pair products, 12 squares) against the label, using days 0..d-1 only." % len(names))
    print("T13 columns: cut day d | mean IC of f07*f10 | its t | its rank among the 78 by |t| | best other term and its t")
    for d in (60, 125, 250, 375, 500, 750, 1000, 1250, 1500):
        m = ics[:, :d].mean(axis=1)
        s = ics[:, :d].std(axis=1, ddof=1) / np.sqrt(d)
        tv = m / s
        order = np.argsort(-np.abs(tv))
        rank = int(np.flatnonzero(order == target)[0]) + 1
        other = order[0] if order[0] != target else order[1]
        print("T13   d=%4d | %+.4f | t=%+5.2f | rank %2d | %s t=%+5.2f" % (d, m[target], tv[target], rank, names[other], tv[other]))


if __name__ == "__main__":
    main()
