# VARIANT of fullA_sizedD.py (seat B.2, stage r1e2): red-team (c) at ordinary gross 0.7: the EMA book at the daily size of fullD_band_g070.py
"""Group B (seat B.2), stage r1e2, red-team control "same amount of book": the EMA book at the band book's daily size.

A banded slow book drifts away from its target gross, and seat B.1 showed that a smaller ordinary-day
book next to a full burst-day book raises the Sharpe ratio by itself (M000025).  This control separates
what the band does to TRADING from what it does to SIZE: on an ordinary day it holds the control arm's
direction (fullA_ema.py: EMA of the slow forecast) at the gross exposure that the leap arm's slow book
(fullD_band.py) has on the same day; on a burst day both arms are at gross 1 and it holds the control
arm's burst book.  The leap arm's slow book is computed here only to read its gross; none of its
weights are held.

If this control scores as high as the leap arm, the leap arm's lead over the control is a sizing
effect, not a trading-rule effect.  No f01, nothing built from past returns.
Hard-coded: slopes 5.1, 5.8, 4.9 (scout, dev-fitted), HL_F03 and HL_PROD (best of the dev scan),
PRE_HL 1 and H_REL 0.50 (fixed beforehand), G_ORD.
"""

import numpy as np

SLOPE_F03 = 5.1
SLOPE_PROD = 5.8
SLOPE_BURST = 4.9
BURST_SD = 3.0
HL_F03 = 2.5
HL_PROD = 2.5
PRE_HL = 1.0
H_REL = 0.50
G_ORD = 0.7

_rows = 0
_sd_sum = 0.0
_ema3 = None     # control arm: EMA of the f03 leg
_emap = None     # control arm: EMA of the product leg
_ema = None      # leap arm: EMA (half-life PRE_HL) of the whole slow forecast
_shadow = None   # the leap arm's slow book, kept only for its gross


def _legs(x):
    a = x[:, 3]
    p = x[:, 7] * x[:, 10]
    return SLOPE_F03 * (a - a.mean()), SLOPE_PROD * (p - p.mean())


def _alpha(half_life):
    return 1.0 if half_life <= 0 else 1.0 - 0.5 ** (1.0 / half_life)


def _band_step(book, target, h):
    """Nearest-edge move into [target + delta - h, target + delta + h], delta such that the moves sum to 0."""
    base = float(book.sum())

    def moved(delta):
        return np.minimum(np.maximum(book, target + delta - h), target + delta + h)

    w = moved(0.0)
    f0 = float(w.sum()) - base
    if f0 == 0.0:
        return w
    reach = float(np.abs(target - book).max()) + h
    lo, hi = (-reach, 0.0) if f0 > 0.0 else (0.0, reach)
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        fm = float(moved(mid).sum()) - base
        if f0 > 0.0:
            if fm > 0.0:
                hi = mid
            else:
                lo = mid
        else:
            if fm < 0.0:
                lo = mid
            else:
                hi = mid
    return moved(lo if f0 > 0.0 else hi)


def positions(features_hist, returns_hist):
    global _rows, _sd_sum, _ema3, _emap, _ema, _shadow
    n = features_hist.shape[0]
    n_assets = features_hist.shape[1]
    a3 = _alpha(HL_F03)
    ap = _alpha(HL_PROD)
    a1 = _alpha(PRE_HL)
    for s in range(_rows, n):
        f3, fp = _legs(features_hist[s])
        f = f3 + fp
        if _ema3 is None:
            _ema3 = f3.copy()
            _emap = fp.copy()
            _ema = f.copy()
        else:
            _ema3 = _ema3 + a3 * (f3 - _ema3)
            _emap = _emap + ap * (fp - _emap)
            _ema = _ema + a1 * (f - _ema)
        g = np.abs(f).sum()
        if g > 0.0:
            _sd_sum += float((f / g).std())
    _rows = n
    h = H_REL * G_ORD * _sd_sum / n
    if _shadow is None:
        _shadow = np.zeros(n_assets)

    # the leap arm's slow book, for its gross only
    forecast = _ema - _ema.mean()
    scale = np.abs(forecast).sum()
    if scale > 0.0:
        wb = _band_step(_shadow, G_ORD * forecast / scale, h)
        wb = wb - wb.mean()
        g = np.abs(wb).sum()
        if g > 1.0:
            wb = wb / g
        _shadow = wb
    size = float(np.abs(_shadow).sum())

    # the control arm's weights at that size (burst days: gross 1, as in both arms)
    today = features_hist[-1]
    target = _ema3 + _emap
    f05 = today[:, 5]
    if f05.std() > BURST_SD:
        target = target + SLOPE_BURST * (f05 - f05.mean())
        size = 1.0
    target = target - target.mean()
    gross = np.abs(target).sum()
    if gross <= 0.0:
        return np.zeros(n_assets)
    return size * target / gross
