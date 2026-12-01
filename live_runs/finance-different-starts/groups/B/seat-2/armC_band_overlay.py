"""Seat B.2, arm C: the no-trade band on the SLOW target only, with a separate one-day burst leg.

It separates the two predictions of conjecture M000011: against arm A (EMA + one-day burst leg) it
isolates prediction (a), the band in place of smoothing on the slow leg, because both pay the full
burst round trip; arm B (one band for the whole target) against this arm isolates prediction (b).

    slow book : band of half-width h around  5.8 * demeaned(f07*f10) / sum|.|   (gross-1 slow target)
    burst day : returned weights = slow book + 4.9 * demeaned(f05) / sum|slow forecast|, which the
                evaluator scales back to gross 1; the slow book itself keeps following its own band
    h = H_REL * (mean over the days seen so far of the cross-sectional sd of the gross-1 slow target)

State: _slow_book is the slow book after the evaluator's own steps (mean removed, gross capped at 1):
on every day that is not a burst day it is exactly the book the evaluator holds.  It is empty at the
first call of an evaluation, whatever t is, and is never rebuilt from the history.
No f01, nothing built from past returns.  Hard-coded: slopes 5.8 and 4.9 (scout, dev-fitted), H_REL.
"""

import numpy as np

SLOPE_SLOW = 5.8
SLOPE_BURST = 4.9
BURST_SD = 3.0
H_REL = 0.50

_rows = 0
_sd_sum = 0.0
_slow_book = None


def _slow(x):
    p = x[:, 7] * x[:, 10]
    return SLOPE_SLOW * (p - p.mean())


def positions(features_hist, returns_hist):
    global _rows, _sd_sum, _slow_book
    n = features_hist.shape[0]
    n_assets = features_hist.shape[1]
    for s in range(_rows, n):
        f = _slow(features_hist[s])
        g = np.abs(f).sum()
        if g > 0.0:
            _sd_sum += float((f / g).std())
    _rows = n
    h = H_REL * _sd_sum / n

    if _slow_book is None:
        _slow_book = np.zeros(n_assets)

    today = features_hist[-1]
    forecast = _slow(today)
    scale = np.abs(forecast).sum()
    target = forecast / scale if scale > 0.0 else forecast

    d = target - _slow_book
    w = _slow_book + np.sign(d) * np.maximum(np.abs(d) - h, 0.0)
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
