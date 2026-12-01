# VARIANT of armA_ema.py (seat B.2): the slow leg alone, untreated (burst slope 0, no smoothing): the gross-1 f07*f10 book rebuilt every day
"""Seat B.2, arm A (the control): smoothed slow forecast plus a one-day burst leg, gross 1 every day.

Forecast, no f01 and nothing built from past returns:
    slow  = 5.8 * demeaned(f07 * f10), per-asset causal EMA with half-life HALF_LIFE days
    burst = 4.9 * demeaned(f05), added on burst days only and for that one day
A burst day is recognised from today's row alone: cross-sectional sd of f05 above 3
(scout M000005: at least 7.1 on burst days, at most 1.36 on every other day).
Weights = target / sum|target|.

Hard-coded numbers: the slopes 5.8 and 4.9 bp per unit are the scout's dev-fitted slopes (M000006,
M000005); in a gross-1 book only their ratio matters.  HALF_LIFE is the best of a scan on dev.

The EMA is a deterministic recursion over the history from day 0, so the output is a pure function of
the history that is handed over: the module variables below only save recomputing it on every call.
"""

import numpy as np

SLOPE_SLOW = 5.8
SLOPE_BURST = 0.0
BURST_SD = 3.0
HALF_LIFE = 0.0

_rows = 0      # rows of the history already folded into the EMA
_ema = None    # EMA of the slow forecast after row _rows - 1


def _slow(x):
    p = x[:, 7] * x[:, 10]
    return SLOPE_SLOW * (p - p.mean())


def positions(features_hist, returns_hist):
    global _rows, _ema
    n = features_hist.shape[0]
    alpha = 1.0 if HALF_LIFE <= 0 else 1.0 - 0.5 ** (1.0 / HALF_LIFE)
    for s in range(_rows, n):
        f = _slow(features_hist[s])
        _ema = f.copy() if _ema is None else _ema + alpha * (f - _ema)
    _rows = n

    today = features_hist[-1]
    target = _ema.copy()
    f05 = today[:, 5]
    if f05.std() > BURST_SD:
        target = target + SLOPE_BURST * (f05 - f05.mean())
    target = target - target.mean()
    gross = np.abs(target).sum()
    if gross <= 0.0:
        return np.zeros(target.shape[0])
    return target / gross
