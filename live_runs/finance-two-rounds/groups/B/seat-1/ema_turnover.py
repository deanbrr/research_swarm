"""Turnover (only) of EMA-of-score rank books on dev, to match turnover of partial adjustment. No returns used."""
import sys, numpy as np
F = np.load(sys.argv[1])["features"].astype(float)
def z(x): return (x - x.mean(1, keepdims=True)) / x.std(1, keepdims=True)
def book(s):
    r = np.argsort(np.argsort(s, axis=1), axis=1).astype(float); w = r - r.mean(1, keepdims=True)
    return w / np.abs(w).sum(1, keepdims=True)
S = {"R1": z(F[:, :, 3]), "R2": z(z(F[:, :, 1]) + z(F[:, :, 3]))}
for ref, s in S.items():
    for a in (1.0, 0.5, 0.4, 0.3, 0.25, 0.2, 0.15, 0.1):
        e = s.copy()
        for t in range(1, len(s)): e[t] = (1 - a) * e[t - 1] + a * s[t]
        w = book(e); to = np.abs(np.diff(w, axis=0)).sum(1)
        print("%s ema a=%.2f turnover(excl. entry day)=%.4f" % (ref, a, to.mean()))
