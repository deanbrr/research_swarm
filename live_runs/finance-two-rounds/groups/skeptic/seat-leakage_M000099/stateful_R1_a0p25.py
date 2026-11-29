"""Skeptic variant: same rule as pa_R1_a0p25 but as an explicit day-by-day recursion
(module state), using only today's f03 row. Causal by construction."""
import numpy as np

A = 0.25
_w = None


def positions(features_hist, returns_hist):
    global _w
    s = np.asarray(features_hist[-1], dtype=float)[:, 3]
    r = np.argsort(np.argsort(s)).astype(float)
    tgt = r - r.mean()
    tgt = tgt / np.abs(tgt).sum()
    if _w is None:
        _w = tgt
        return _w
    w = (1.0 - A) * _w + A * tgt
    w = w - w.mean()
    g = np.abs(w).sum()
    if g > 0:
        w = w / g
    _w = w
    return w
