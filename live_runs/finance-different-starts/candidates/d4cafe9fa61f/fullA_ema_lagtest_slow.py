# VARIANT of fullA_ema_lagtest.py (seat B.2, stage r1e2): slow legs one day older, burst leg on time
"""Group B (seat B.2), stage r1e2, RED-TEAM variant of fullA_ema_g070.py: the same book with older feature rows.

A timing audit, never a finalist.  The book of fullA_ema_g070.py (the group's f01-free control book on the
merged carrier with two-level sizing) decides day t from feature rows 0..t.  Here
    LAG_SLOW  = 1 : the two slow legs (f03, f07*f10) use rows 0..t-1 only
    LAG_BURST = 1 : the burst test and the f05 leg use row t-1 (the book enters a burst one day late)
With both at 0 this file returns exactly the weights of fullA_ema_g070.py.  With a lag the book holds nothing
on day 0, where no older row exists.  No f01, nothing built from past returns.
"""

import numpy as np

SLOPE_F03 = 5.1
SLOPE_PROD = 5.8
SLOPE_BURST = 4.9
BURST_SD = 3.0
HL_F03 = 2.5
HL_PROD = 2.5
G_ORD = 0.7
LAG_SLOW = 1
LAG_BURST = 0

_rows = 0       # rows of the history already folded into the EMAs
_ema3 = None
_emap = None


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
    upto = n - LAG_SLOW
    for s in range(_rows, upto):
        f3, fp = _legs(features_hist[s])
        if _ema3 is None:
            _ema3 = f3.copy()
            _emap = fp.copy()
        else:
            _ema3 = _ema3 + a3 * (f3 - _ema3)
            _emap = _emap + ap * (fp - _emap)
    _rows = max(_rows, upto)

    target = np.zeros(n_assets) if _ema3 is None else _ema3 + _emap
    size = G_ORD
    b = n - 1 - LAG_BURST
    if b >= 0:
        f05 = features_hist[b][:, 5]
        if f05.std() > BURST_SD:
            target = target + SLOPE_BURST * (f05 - f05.mean())
            size = 1.0
    target = target - target.mean()
    gross = np.abs(target).sum()
    if gross <= 0.0:
        return np.zeros(n_assets)
    return size * target / gross
