"""Skeptic variant of candidate 67efb38bd4ae (claim M000091): WALK-FORWARD SLOPES.

The snapshot hard-codes three slopes fitted on all 1500 dev days (5.1, 5.8, 4.9). Here they are
re-estimated at every decision from PAST (features, label) pairs only: a joint pooled least-squares
fit, without intercept, of the market-demeaned label in bp on the snapshot's own three legs
(2-day EMA of demeaned f03, 2.75-day EMA of demeaned f07*f10, demeaned f05 on burst days), over
days 0..t-1. returns_hist[s] is the label of features_hist[s] and exists for s <= t-1.

While fewer than BURN = 250 labelled days exist the snapshot's constants are used, so days 0..249
are NOT walk-forward; every day from 250 on is, which covers the evaluator's second and third
thirds (days 500-999 and 1000-1499) entirely. Half-lives, burst rule and sizing are the snapshot's.
"""
import numpy as np
from scipy.signal import lfilter

F3 = 3
F5 = 5
F7 = 7
F10 = 10
B3 = 5.1
BP = 5.8
B5 = 4.9
HL3 = 2.0
HLP = 2.75
BURST_SD = 3.0
BURST_REL = 3.0
G_ORD = 0.7
BURN = 250


def _ema(x, half_life):
    """Causal per-asset EMA along axis 0, started at the first row."""
    a = 1.0 - 0.5 ** (1.0 / half_life)
    zi = ((1.0 - a) * x[0])[None, :]
    y, _zf = lfilter([a], [1.0, -(1.0 - a)], x, axis=0, zi=zi)
    return y


def positions(features_hist, returns_hist):
    feats = np.asarray(features_hist, dtype=float)
    rets = np.asarray(returns_hist, dtype=float)
    t = feats.shape[0] - 1
    n = feats.shape[1]

    x3 = feats[:, :, F3]
    x3 = x3 - x3.mean(axis=1, keepdims=True)
    xp = feats[:, :, F7] * feats[:, :, F10]
    xp = xp - xp.mean(axis=1, keepdims=True)
    e3 = _ema(x3, HL3)
    ep = _ema(xp, HLP)

    x5 = feats[:, :, F5]
    s5 = x5.std(axis=1)
    thr = BURST_SD
    if t > 0:
        thr = min(BURST_SD, BURST_REL * float(np.median(s5[:t])))
    burst_today = bool(s5[t] > thr)

    b3, bp, b5 = B3, BP, B5
    m = min(t, rets.shape[0])                       # labelled days: 0..m-1
    if m >= BURN:
        y = (rets[:m] - rets[:m].mean(axis=1, keepdims=True)) * 1e4
        past_burst = s5[:m] > thr                   # today's threshold, itself built from past days only
        x5c = x5[:m] - x5[:m].mean(axis=1, keepdims=True)
        a_mat = np.stack([e3[:m].ravel(), ep[:m].ravel(), (x5c * past_burst[:, None]).ravel()], axis=1)
        gram = a_mat.T @ a_mat
        rhs = a_mat.T @ y.ravel()
        sol = np.linalg.lstsq(gram, rhs, rcond=None)[0]
        if np.isfinite(sol).all():
            b3, bp, b5 = float(sol[0]), float(sol[1]), float(sol[2])

    f = b3 * e3[t] + bp * ep[t]
    if burst_today:
        f = f + b5 * (x5[t] - x5[t].mean())
    gross_f = float(np.abs(f).sum())
    if not np.isfinite(gross_f) or gross_f <= 0.0:
        return np.zeros(n)
    return (1.0 if burst_today else G_ORD) * f / gross_f
