"""Skeptic variant of candidate 67efb38bd4ae (claim M000091): BURST RULE WITHOUT THE DEV-DERIVED CONSTANT.

Identical to the snapshot except for the marked lines: the absolute threshold 3.0 (read off the
whole dev sample) is gone. A day is a burst day if its cross-sectional sd of f05 is above
BURST_REL times the median of that sd over PAST days only; day 0, which has no past, is ordinary.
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

    x5 = feats[:, :, F5]
    s5 = x5.std(axis=1)
    burst_today = False                                              # <-- day 0: no past, ordinary
    if t > 0:                                                        # <--
        burst_today = bool(s5[t] > BURST_REL * float(np.median(s5[:t])))   # <-- past days only, no constant

    f = slow[t].copy()
    if burst_today:
        f = f + B5 * (x5[t] - x5[t].mean())
    gross_f = float(np.abs(f).sum())
    if not np.isfinite(gross_f) or gross_f <= 0.0:
        return np.zeros(n)
    return (1.0 if burst_today else G_ORD) * f / gross_f
