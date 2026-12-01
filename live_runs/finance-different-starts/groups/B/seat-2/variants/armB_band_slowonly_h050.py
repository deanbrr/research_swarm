# VARIANT of armB_band.py (seat B.2): the slow leg alone (burst slope 0): band at the solver's half-width, 0.50
"""Seat B.2, arm B (the leap, conjecture M000011): one no-trade band around the whole gross-1 target.

Same forecast and same sizing as arm A, no f01 and nothing built from past returns:
    target = 5.8 * demeaned(f07 * f10)  [+ 4.9 * demeaned(f05) on a burst day], scaled to gross 1
A burst day is recognised from today's row alone: cross-sectional sd of f05 above 3.
Trading rule, per asset:   d = target - w ;   w <- w + sign(d) * max(|d| - h, 0)
(nothing inside the band, a move to the nearest edge outside it), with
    h = H_REL * (mean over the days seen so far of the cross-sectional sd of the gross-1 SLOW target).
H_REL = 0.50 is the half-width the scalar control solver gives at this forecast's regime
(phi 0.94, c = 10 bp / 5.54 bp = 1.80); it was fixed before any run and is not tuned.

State.  The rule is path dependent.  _book is the book the evaluator holds: after the band step the
mean is subtracted and the gross is capped at 1, exactly as the evaluator does, and that vector is
both returned and kept.  The book is empty at the first call of an evaluation, whatever t is, and is
never rebuilt from the history.  _sd_sum is a function of the history only (the band's unit).

Hard-coded numbers: the slopes 5.8 and 4.9 (scout, dev-fitted; only their ratio matters) and H_REL.
"""

import numpy as np

SLOPE_SLOW = 5.8
SLOPE_BURST = 0.0
BURST_SD = 3.0
H_REL = 0.50

_rows = 0       # rows of the history already folded into _sd_sum
_sd_sum = 0.0   # sum over those rows of the cross-sectional sd of the gross-1 slow target
_book = None    # the evaluator's book after the last call


def _slow(x):
    p = x[:, 7] * x[:, 10]
    return SLOPE_SLOW * (p - p.mean())


def positions(features_hist, returns_hist):
    global _rows, _sd_sum, _book
    n = features_hist.shape[0]
    n_assets = features_hist.shape[1]
    for s in range(_rows, n):
        f = _slow(features_hist[s])
        g = np.abs(f).sum()
        if g > 0.0:
            _sd_sum += float((f / g).std())
    _rows = n
    h = H_REL * _sd_sum / n

    if _book is None:
        _book = np.zeros(n_assets)

    today = features_hist[-1]
    target = _slow(today)
    f05 = today[:, 5]
    if f05.std() > BURST_SD:
        target = target + SLOPE_BURST * (f05 - f05.mean())
    target = target - target.mean()
    gross = np.abs(target).sum()
    if gross > 0.0:
        target = target / gross

    d = target - _book
    w = _book + np.sign(d) * np.maximum(np.abs(d) - h, 0.0)

    # what the evaluator will do with w: subtract the mean, cap the gross at 1
    w = w - w.mean()
    gross = np.abs(w).sum()
    if gross > 1.0:
        w = w / gross
    _book = w
    return w.copy()
