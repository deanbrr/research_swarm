"""Test 3b: is there a same-day spike of f03 against its own label in ANY third of dev?

Usage: python -I t6_by_third.py <train.npz> <series_dir> <E_lag0> <E_lag1>

Reason for the test: the seat's lag test (M000069) and mine (E000141 vs E000138) put the whole cost of one
day of lag in the middle third (paired z about -4).  A label leak confined to part of the sample would look
like that.  If f03 held its own label in days 500-999, its IC at k = 0 would stand above BOTH neighbours
(k = -1 and k = +1) there.  Diagnostics of the public panel; no score is computed.
"""
import json
import sys

import numpy as np
from scipy.stats import rankdata

train_path, series_dir, e0, e1 = sys.argv[1:5]
z = np.load(train_path, allow_pickle=False)
X = np.asarray(z["features"], dtype=np.float64)[:, :, 3]
R = np.asarray(z["fwd_returns"], dtype=np.float64)
T, N = X.shape


def xs_rank(a):
    return np.apply_along_axis(rankdata, 1, a)


def daily_ic(sig, lab):
    a = xs_rank(sig)
    b = xs_rank(lab)
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    return (a * b).sum(axis=1) / np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))


def mt(v):
    v = np.asarray(v, dtype=float)
    return float(v.mean()), float(v.mean() / (v.std(ddof=1) / np.sqrt(v.size)))


# daily ICs for k = -3 .. +3 on the common days 3 .. T-4
idx = np.arange(3, T - 3)
ic = {k: daily_ic(X[idx + k], R[idx]) for k in range(-3, 4)}
xc = X - X.mean(axis=0, keepdims=True)
print("raw f03 against the label of day t, by third of dev (days 3 .. %d used); IC(k) = Spearman corr(f03[t+k], fwd_returns[t])" % (T - 4))
print("third        IC(-2)    IC(-1)    IC(0)     IC(+1)    IC(+2)   | spike IC(0)-mean(IC(-1),IC(+1))  t     | IC(0)-IC(-1)   t     | IC(+1)-IC(-1)  t     | rho")
for name, lo, hi in (("days 0-499", 0, 500), ("days 500-999", 500, 1000), ("days 1000-1499", 1000, 1500), ("all days", 0, 1500)):
    sel = (idx >= lo) & (idx < hi)
    m = {k: float(ic[k][sel].mean()) for k in ic}
    sp, spt = mt(ic[0][sel] - 0.5 * (ic[-1][sel] + ic[1][sel]))
    d1, d1t = mt(ic[0][sel] - ic[-1][sel])
    asy, asyt = mt(ic[1][sel] - ic[-1][sel])
    seg = xc[lo:hi]
    rho = float(np.mean((seg[1:] * seg[:-1]).sum(axis=0) / (seg * seg).sum(axis=0)))
    print("%-14s %+.5f  %+.5f  %+.5f  %+.5f  %+.5f | %+.5f                    %+5.2f | %+.5f   %+5.2f | %+.5f   %+5.2f | %.4f"
          % (name, m[-2], m[-1], m[0], m[1], m[2], sp, spt, d1, d1t, asy, asyt, rho))
print("an exogenous AR(1) feature expects spike = IC(0) * (1 - rho) and IC(0) - IC(-1) = IC(0) * (1 - rho): about 0.1 of IC(0)")

# what one day of lag costs, by third, in return terms (from the evaluator's own daily net series)
s0 = np.asarray(json.load(open(f"{series_dir}/{e0}.json"))["unit_scores"], dtype=float)
s1 = np.asarray(json.load(open(f"{series_dir}/{e1}.json"))["unit_scores"], dtype=float)
print()
print("mean daily net return of the evaluator's series, bp: %s (unlagged) and %s (LAG = 1), by third" % (e0, e1))
for name, lo, hi in (("days 0-499", 0, 500), ("days 500-999", 500, 1000), ("days 1000-1499", 1000, 1500), ("all days", 0, 1500)):
    a, b = s0[lo:hi].mean() * 1e4, s1[lo:hi].mean() * 1e4
    d = (s1[lo:hi] - s0[lo:hi]) * 1e4
    print("%-14s unlagged %+.3f  lagged %+.3f  difference %+.3f (se %.3f, t=%+.2f)"
          % (name, a, b, d.mean(), d.std(ddof=1) / np.sqrt(d.size), d.mean() / (d.std(ddof=1) / np.sqrt(d.size))))
