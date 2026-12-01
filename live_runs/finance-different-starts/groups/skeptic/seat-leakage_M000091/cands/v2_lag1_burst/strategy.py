"""Skeptic variant of candidate 67efb38bd4ae (claim M000091): THE f05 BURST LEG ARRIVES ONE DAY LATE.

The slow carrier (f03 and f07*f10 legs) is the snapshot's and is on time. Only f05 is read one day
late: at the close of day t the book knows f05 up to day t-1. If day t-1 was a burst day (the
snapshot's rule, evaluated as of day t-1) its demeaned f05 is added today and today is sized at
gross 1; today's own f05 is not looked at. Constants are the snapshot's.
"""
import numpy as np
from scipy.signal import lfilter

F3 = 3
F5 = 5
F7 = 7
F10 = 10
B3 = 5.1
BP = 5.8
B5 = 4.9
HL3 = 2.0
HLP = 2.75
BURST_SD = 3.0
BURST_REL = 3.0
G_ORD = 0.7


def _ema(x, half_life):
    """Causal per-asset EMA along axis 0, started at the first row."""
    a = 1.0 - 0.5 ** (1.0 / half_life)
    zi = ((1.0 - a) * x[0])[None, :]
    y, _zf = lfilter([a], [1.0, -(1.0 - a)], x, axis=0, zi=zi)
    return y


def positions(features_hist, returns_hist):
    feats = np.asarray(features_hist, dtype=float)
    t = feats.shape[0] - 1
    n = feats.shape[1]

    x3 = feats[:, :, F3]
    x3 = x3 - x3.mean(axis=1, keepdims=True)
    xp = feats[:, :, F7] * feats[:, :, F10]
    xp = xp - xp.mean(axis=1, keepdims=True)
    slow = B3 * _ema(x3, HL3) + BP * _ema(xp, HLP)

    f = slow[t].copy()
    burst_known = False
    if t >= 1:
        u = t - 1                                   # the latest day whose f05 is known
        x5 = feats[: u + 1, :, F5]
        s5 = x5.std(axis=1)
        thr = BURST_SD
        if u > 0:
            thr = min(BURST_SD, BURST_REL * float(np.median(s5[:u])))
        burst_known = bool(s5[u] > thr)
        if burst_known:
            f = f + B5 * (x5[u] - x5[u].mean())
    gross_f = float(np.abs(f).sum())
    if not np.isfinite(gross_f) or gross_f <= 0.0:
        return np.zeros(n)
    return (1.0 if burst_known else G_ORD) * f / gross_f
