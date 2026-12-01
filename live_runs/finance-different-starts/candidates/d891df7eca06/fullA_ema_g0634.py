# VARIANT of fullA_ema.py (seat B.2, stage r1e2), red-team (c) with a constant level: constant ordinary gross 0.634 = mean ordinary gross of the sized banded book fullD_band_g070.py
"""Group B (seat B.2), stage r1e2: the f01-free book on the group's FULL carrier, control arm (EMA).

Forecast in bp, no f01 and nothing built from past returns:
    slow  = 5.1 * EMA(demeaned f03, half-life HL_F03) + 5.8 * EMA(demeaned f07*f10, half-life HL_PROD)
    burst = 4.9 * demeaned f05, added on burst days only and for that one day
A burst day is recognised from today's row alone: cross-sectional sd of f05 above 3
(scout M000005: at least 7.1 on burst days, at most 1.36 on every other day).

Sizing (two-level, seat B.1's result M000025): an ordinary day holds the slow book at gross G_ORD,
a burst day holds slow + burst at gross 1.  G_ORD = 1 is the plain gross-1 book.

Hard-coded numbers: the slopes 5.1, 5.8 and 4.9 bp per unit are the scout's dev-fitted slopes
(M000004, M000006, M000005), so dev scores are in-sample for them; only their ratios matter.
HL_F03 and HL_PROD are the best of a scan on dev.  G_ORD.

The EMAs are deterministic recursions over the history from day 0, so the output is a pure function
of the history that is handed over: the module variables only save recomputing it on every call.
"""

import numpy as np

SLOPE_F03 = 5.1
SLOPE_PROD = 5.8
SLOPE_BURST = 4.9
BURST_SD = 3.0
HL_F03 = 2.5
HL_PROD = 2.5
G_ORD = 0.634

_rows = 0       # rows of the history already folded into the EMAs
_ema3 = None    # EMA of the f03 leg after row _rows - 1
_emap = None    # EMA of the product leg after row _rows - 1


def _legs(x):
    a = x[:, 3]
    p = x[:, 7] * x[:, 10]
    return SLOPE_F03 * (a - a.mean()), SLOPE_PROD * (p - p.mean())


def _alpha(half_life):
    return 1.0 if half_life <= 0 else 1.0 - 0.5 ** (1.0 / half_life)


def positions(features_hist, returns_hist):
    global _rows, _ema3, _emap
    n = features_hist.shape[0]
    n_assets = features_hist.shape[1]
    a3 = _alpha(HL_F03)
    ap = _alpha(HL_PROD)
    for s in range(_rows, n):
        f3, fp = _legs(features_hist[s])
        if _ema3 is None:
            _ema3 = f3.copy()
            _emap = fp.copy()
        else:
            _ema3 = _ema3 + a3 * (f3 - _ema3)
            _emap = _emap + ap * (fp - _emap)
    _rows = n

    today = features_hist[-1]
    target = _ema3 + _emap
    size = G_ORD
    f05 = today[:, 5]
    if f05.std() > BURST_SD:
        target = target + SLOPE_BURST * (f05 - f05.mean())
        size = 1.0
    target = target - target.mean()
    gross = np.abs(target).sum()
    if gross <= 0.0:
        return np.zeros(n_assets)
    return size * target / gross
