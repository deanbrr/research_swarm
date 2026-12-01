"""Seat B.2, diagnostic variant of arm B: the same one band, made dollar neutral by a common shift.

Why.  Arm B applies the scalar rule asset by asset: w <- w + sign(d) * max(|d| - h, 0).  The moves of
one day do not sum to zero, and the evaluator then subtracts their mean from all 40 weights: every
net band move becomes a small trade in every asset.  Here the band of every asset is shifted by one
common amount delta, chosen each day so that the moves sum to zero:
    w_i <- clip(w_i, target_i + delta - h, target_i + delta + h),   sum_i w_i unchanged (= 0)
A common shift of the targets does not change the book the evaluator scores (it removes the mean),
and delta is the multiplier of the dollar-neutrality constraint that couples the 40 scalar problems.
No new parameter: delta is determined by the constraint (the root nearest to 0 is taken).

Everything else is arm B: target = 5.8 * demeaned(f07*f10) [+ 4.9 * demeaned(f05) on a burst day,
cross-sectional sd of f05 above 3], scaled to gross 1; h = H_REL * mean cross-sectional sd of the
gross-1 slow target; the book is module state equal to the evaluator's book, empty at the first call
of an evaluation whatever t is, never rebuilt from the history.  No f01, nothing from past returns.
Hard-coded: slopes 5.8 and 4.9 (scout, dev-fitted), H_REL 0.50 (solver, not tuned).
"""

import numpy as np

SLOPE_SLOW = 5.8
SLOPE_BURST = 4.9
BURST_SD = 3.0
H_REL = 0.50

_rows = 0
_sd_sum = 0.0
_book = None


def _slow(x):
    p = x[:, 7] * x[:, 10]
    return SLOPE_SLOW * (p - p.mean())


def _band_step(book, target, h):
    """Nearest-edge move into the band [target + delta - h, target + delta + h], delta such that the moves sum to 0."""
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

    w = _band_step(_book, target, h)

    # what the evaluator will do with w: subtract the mean (rounding only here), cap the gross at 1
    w = w - w.mean()
    gross = np.abs(w).sum()
    if gross > 1.0:
        w = w / gross
    _book = w
    return w.copy()
