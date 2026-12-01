"""Seat B.2 SCRATCH (not evaluated, not a finalist): a lead for the exchange stage.

Arm C's layout (band on the slow book, separate one-day burst leg) with two changes that the round-1
diagnostics point to: the band is dollar neutral (common shift, as in armB_band_neutral.py), and it is
put around a lightly SMOOTHED slow forecast (per-asset EMA, half-life PRE_HL days; 0 = raw).
PRE_HL is a new parameter: it must be fixed before any evaluation, not scanned on dev.
"""

import numpy as np

SLOPE_SLOW = 5.8
SLOPE_BURST = 4.9
BURST_SD = 3.0
H_REL = 0.50
PRE_HL = 1.0
NEUTRAL = True

_rows = 0
_sd_sum = 0.0
_ema = None
_slow_book = None


def _slow(x):
    p = x[:, 7] * x[:, 10]
    return SLOPE_SLOW * (p - p.mean())


def _band_step(book, target, h):
    base = float(book.sum())

    def moved(delta):
        return np.minimum(np.maximum(book, target + delta - h), target + delta + h)

    w = moved(0.0)
    f0 = float(w.sum()) - base
    if f0 == 0.0 or not NEUTRAL:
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
    h = H_REL * _sd_sum / n
    if _slow_book is None:
        _slow_book = np.zeros(n_assets)

    today = features_hist[-1]
    forecast = _ema - _ema.mean()
    scale = np.abs(forecast).sum()
    target = forecast / scale if scale > 0.0 else forecast

    w = _band_step(_slow_book, target, h)
    w = w - w.mean()
    gross = np.abs(w).sum()
    if gross > 1.0:
        w = w / gross
    _slow_book = w

    f05 = today[:, 5]
    if f05.std() > BURST_SD and scale > 0.0:
        out = w + SLOPE_BURST * (f05 - f05.mean()) / scale
        out = out - out.mean()
        gross = np.abs(out).sum()
        if gross > 1.0:
            out = out / gross
        return out
    return w.copy()
