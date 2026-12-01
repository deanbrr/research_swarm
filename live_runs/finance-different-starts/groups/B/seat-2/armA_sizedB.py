"""Seat B.2, red-team control "same amount of book": arm A's book at arm B's daily size.

The banded book (arm B) drifts below gross 1, most of all on burst days.  This control separates what
the band does to TRADING from what it does to SIZE: it holds arm A's weights (EMA of the slow
forecast plus a one-day burst leg, gross 1) multiplied by the gross exposure that arm B's book has on
the same day.  Arm B's book is computed here only to read its gross; none of its weights are held.

If this control scores as high as arm B, arm B's lead over arm A is a sizing effect, not a
trading-rule effect.  No f01, nothing built from past returns.
Hard-coded: slopes 5.8 and 4.9 (scout, dev-fitted), HALF_LIFE (best of the dev scan), H_REL (solver).
"""

import numpy as np

SLOPE_SLOW = 5.8
SLOPE_BURST = 4.9
BURST_SD = 3.0
HALF_LIFE = 2.75
H_REL = 0.50

_rows = 0
_ema = None
_sd_sum = 0.0
_shadow = None   # arm B's book (the evaluator's view of it), kept only for its gross


def _slow(x):
    p = x[:, 7] * x[:, 10]
    return SLOPE_SLOW * (p - p.mean())


def positions(features_hist, returns_hist):
    global _rows, _ema, _sd_sum, _shadow
    n = features_hist.shape[0]
    n_assets = features_hist.shape[1]
    alpha = 1.0 if HALF_LIFE <= 0 else 1.0 - 0.5 ** (1.0 / HALF_LIFE)
    for s in range(_rows, n):
        f = _slow(features_hist[s])
        _ema = f.copy() if _ema is None else _ema + alpha * (f - _ema)
        g = np.abs(f).sum()
        if g > 0.0:
            _sd_sum += float((f / g).std())
    _rows = n
    h = H_REL * _sd_sum / n
    if _shadow is None:
        _shadow = np.zeros(n_assets)

    today = features_hist[-1]
    f05 = today[:, 5]
    is_burst = f05.std() > BURST_SD
    burst = SLOPE_BURST * (f05 - f05.mean()) if is_burst else 0.0

    # arm B's book, for its gross only
    tb = _slow(today) + burst
    tb = tb - tb.mean()
    g = np.abs(tb).sum()
    if g > 0.0:
        tb = tb / g
    d = tb - _shadow
    wb = _shadow + np.sign(d) * np.maximum(np.abs(d) - h, 0.0)
    wb = wb - wb.mean()
    g = np.abs(wb).sum()
    if g > 1.0:
        wb = wb / g
    _shadow = wb
    size = float(np.abs(wb).sum())

    # arm A's weights at that size
    ta = _ema + burst
    ta = ta - ta.mean()
    g = np.abs(ta).sum()
    if g <= 0.0:
        return np.zeros(n_assets)
    return size * ta / g
