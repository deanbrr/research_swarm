"""Skeptic variant of candidate 67efb38bd4ae (claim M000091): NO f05 AT ALL, EVERY FEATURE ROW FIVE DAYS OLDER.

The slow carrier of the snapshot (2-day EMA of demeaned f03 and 2.75-day EMA of demeaned f07*f10,
slopes 5.1 and 5.8) held at a constant gross of 0.7 every day. No burst leg, no burst-day sizing.
LAG = 5: the decision at the close of day t uses feature rows 0..t-5 (days 0..4 use all the rows they have).
The companion file v3 is the same with LAG = 0.
"""
import numpy as np
from scipy.signal import lfilter

F3 = 3
F7 = 7
F10 = 10
B3 = 5.1
BP = 5.8
HL3 = 2.0
HLP = 2.75
G_ORD = 0.7
LAG = 5


def _ema(x, half_life):
    """Causal per-asset EMA along axis 0, started at the first row."""
    a = 1.0 - 0.5 ** (1.0 / half_life)
    zi = ((1.0 - a) * x[0])[None, :]
    y, _zf = lfilter([a], [1.0, -(1.0 - a)], x, axis=0, zi=zi)
    return y


def positions(features_hist, returns_hist):
    feats = np.asarray(features_hist, dtype=float)
    if LAG > 0 and feats.shape[0] > LAG:
        feats = feats[:-LAG]
    t = feats.shape[0] - 1
    n = feats.shape[1]

    x3 = feats[:, :, F3]
    x3 = x3 - x3.mean(axis=1, keepdims=True)
    xp = feats[:, :, F7] * feats[:, :, F10]
    xp = xp - xp.mean(axis=1, keepdims=True)
    slow = B3 * _ema(x3, HL3) + BP * _ema(xp, HLP)

    f = slow[t].copy()
    gross_f = float(np.abs(f).sum())
    if not np.isfinite(gross_f) or gross_f <= 0.0:
        return np.zeros(n)
    return G_ORD * f / gross_f
