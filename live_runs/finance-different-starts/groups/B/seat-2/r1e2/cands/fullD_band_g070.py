# VARIANT of fullD_band.py (seat B.2, stage r1e2): the two leaps together: the band arm with ordinary days at about gross 0.7, burst days at gross 1
"""Group B (seat B.2), stage r1e2: the f01-free book on the group's FULL carrier, leap arm (no-trade band).

The arm of conjecture M000065: a dollar-neutral no-trade band around a lightly smoothed slow target,
with the f05 burst day kept as a separate one-day leg.

Forecast in bp, no f01 and nothing built from past returns:
    slow  = EMA(5.1 * demeaned f03 + 5.8 * demeaned f07*f10, half-life PRE_HL days)
    burst = 4.9 * demeaned f05, on burst days only (cross-sectional sd of f05 above 3) and for one day
Slow book (the state): every day each weight moves to the nearest edge of the band
    [target_i + delta - h, target_i + delta + h],   target = G_ORD * slow / sum|slow|,
and stays where it is inside it.  delta is one common shift, set each day so that the moves sum to
zero (the multiplier of dollar neutrality; seat B.2's method M000054): without it the evaluator's
own demeaning turns every net band move into a trade in all 40 assets.
    h = H_REL * G_ORD * (mean over the days seen so far of the cross-sectional sd of the gross-1 raw slow target)
Burst day: the returned weights are slow book + G_ORD * burst / sum|slow|, which the gross cap brings
back to gross 1; the slow book itself keeps following its own band, so the day after a burst the book
returns to it.
Sizing (two-level, seat B.1's result M000025): ordinary days at about G_ORD, burst days at gross 1.

State.  _slow_book is the slow book after the evaluator's own steps (mean removed, gross capped at 1):
on every day that is not a burst day it is exactly the book the evaluator holds.  It is empty at the
first call of an evaluation, whatever t is, and is never rebuilt from the history.  The EMA and the
mean cross-sectional sd are deterministic recursions over the history from day 0.

Hard-coded numbers: slopes 5.1, 5.8, 4.9 (scout, dev-fitted: dev scores are in-sample for them);
H_REL 0.50 (the scalar solver's half-width, fixed before any run) and PRE_HL 1 (fixed in M000065
before any run on this carrier); G_ORD.
"""

import numpy as np

SLOPE_F03 = 5.1
SLOPE_PROD = 5.8
SLOPE_BURST = 4.9
BURST_SD = 3.0
PRE_HL = 1.0
H_REL = 0.50
G_ORD = 0.7

_rows = 0
_sd_sum = 0.0
_ema = None
_slow_book = None


def _slow(x):
    a = x[:, 3]
    p = x[:, 7] * x[:, 10]
    return SLOPE_F03 * (a - a.mean()) + SLOPE_PROD * (p - p.mean())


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
    global _rows, _sd_sum, _ema, _slow_book
    n = features_hist.shape[0]
    n_assets = features_hist.shape[1]
    alpha = 1.0 if PRE_HL <= 0 else 1.0 - 0.5 ** (1.0 / PRE_HL)
    for s in range(_rows, n):
        f = _slow(features_hist[s])
        _ema = f.copy() if _ema is None else _ema + alpha * (f - _ema)
        g = np.abs(f).sum()
        if g > 0.0:
            _sd_sum += float((f / g).std())
    _rows = n
    h = H_REL * G_ORD * _sd_sum / n
    if _slow_book is None:
        _slow_book = np.zeros(n_assets)

    today = features_hist[-1]
    forecast = _ema - _ema.mean()
    scale = np.abs(forecast).sum()
    if scale <= 0.0:
        return _slow_book.copy()
    target = G_ORD * forecast / scale

    w = _band_step(_slow_book, target, h)
    # what the evaluator does with w: subtract the mean (rounding only here), cap the gross at 1
    w = w - w.mean()
    gross = np.abs(w).sum()
    if gross > 1.0:
        w = w / gross
    _slow_book = w

    f05 = today[:, 5]
    if f05.std() > BURST_SD:
        out = w + G_ORD * SLOPE_BURST * (f05 - f05.mean()) / scale
        out = out - out.mean()
        gross = np.abs(out).sum()
        if gross > 1.0:
            out = out / gross
        return out
    return w.copy()
