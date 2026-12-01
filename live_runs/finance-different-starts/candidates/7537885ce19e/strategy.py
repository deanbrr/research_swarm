"""Skeptic probe for claim M000091 (candidate 67efb38bd4ae): IS THE HISTORY THE EVALUATOR HANDS POINT-IN-TIME?

The trading rule is the snapshot's, unchanged. Before it runs, every call checks what was handed in
and raises (which makes the evaluation invalid and names the day) if any of this fails:
  1. both arrays are float64, features [t+1, N, F], returns [t, N]: one row fewer, same N;
  2. the first call of the evaluation has exactly one feature row (the dev split starts at t = 0);
  3. every later call has exactly one feature row and one return row more than the call before;
  4. all earlier rows are bitwise what they were at the call before (nothing is restated);
  5. everything is finite;
  6. at the call with 1500 feature rows, the whole history has the fingerprints of the public dev
     file (sum and position-weighted sum of features rows 0..1499 and of returns rows 0..1498,
     computed from train.npz by checksums.py, out/checksums.txt).
A valid evaluation with the snapshot's score therefore means: on dev, call k received exactly the
public rows 0..k of features and 0..k-1 of returns, and nothing else.
This probe is for the dev split only; check 2 fails by design on a held-out split.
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

FSUM = 5717.007697403431
FWSUM = 260085.9852464795
RSUM = -4.373787126626041
RWSUM = -603.2798770777861

_S = {"calls": 0, "feats": None, "rets": None}


def _close(a, b):
    return abs(a - b) <= 1e-9 * max(1.0, abs(b))


def _check(features_hist, returns_hist):
    f = np.asarray(features_hist)
    r = np.asarray(returns_hist)
    k = _S["calls"]
    if f.dtype != np.float64 or r.dtype != np.float64:
        raise ValueError("PIT probe check 1: dtypes %s %s at call %d" % (f.dtype, r.dtype, k))
    if f.ndim != 3 or r.ndim != 2 or r.shape[0] != f.shape[0] - 1 or r.shape[1] != f.shape[1]:
        raise ValueError("PIT probe check 1: shapes %s %s at call %d" % (f.shape, r.shape, k))
    if k == 0:
        if f.shape[0] != 1:
            raise ValueError("PIT probe check 2: first call has %d feature rows" % f.shape[0])
    else:
        pf = _S["feats"]
        pr = _S["rets"]
        if f.shape[0] != pf.shape[0] + 1 or r.shape[0] != pr.shape[0] + 1:
            raise ValueError("PIT probe check 3: history grew by %d feature rows at call %d" % (f.shape[0] - pf.shape[0], k))
        if not np.array_equal(f[:-1], pf):
            raise ValueError("PIT probe check 4: past feature rows restated at call %d" % k)
        if not np.array_equal(r[:-1], pr):
            raise ValueError("PIT probe check 4: past return rows restated at call %d" % k)
    if not (np.isfinite(f).all() and np.isfinite(r).all()):
        raise ValueError("PIT probe check 5: non-finite input at call %d" % k)
    if f.shape[0] == 1500:
        wf = (np.arange(f.size, dtype=np.float64) % 97.0).reshape(f.shape)
        wr = (np.arange(r.size, dtype=np.float64) % 89.0).reshape(r.shape)
        got = (float(f.sum()), float((f * wf).sum()), float(r.sum()), float((r * wr).sum()))
        if not (_close(got[0], FSUM) and _close(got[1], FWSUM) and _close(got[2], RSUM) and _close(got[3], RWSUM)):
            raise ValueError("PIT probe check 6: fingerprints %r at call %d" % (got, k))
    _S["feats"] = f.copy()
    _S["rets"] = r.copy()
    _S["calls"] = k + 1


def _ema(x, half_life):
    """Causal per-asset EMA along axis 0, started at the first row."""
    a = 1.0 - 0.5 ** (1.0 / half_life)
    zi = ((1.0 - a) * x[0])[None, :]
    y, _zf = lfilter([a], [1.0, -(1.0 - a)], x, axis=0, zi=zi)
    return y


def positions(features_hist, returns_hist):
    _check(features_hist, returns_hist)

    feats = np.asarray(features_hist, dtype=float)
    t = feats.shape[0] - 1
    n = feats.shape[1]

    x3 = feats[:, :, F3]
    x3 = x3 - x3.mean(axis=1, keepdims=True)
    xp = feats[:, :, F7] * feats[:, :, F10]
    xp = xp - xp.mean(axis=1, keepdims=True)
    slow = B3 * _ema(x3, HL3) + BP * _ema(xp, HLP)

    x5 = feats[:, :, F5]
    s5 = x5.std(axis=1)
    thr = BURST_SD
    if t > 0:
        thr = min(BURST_SD, BURST_REL * float(np.median(s5[:t])))
    burst_today = bool(s5[t] > thr)

    f = slow[t].copy()
    if burst_today:
        f = f + B5 * (x5[t] - x5[t].mean())
    gross_f = float(np.abs(f).sum())
    if not np.isfinite(gross_f) or gross_f <= 0.0:
        return np.zeros(n)
    return (1.0 if burst_today else G_ORD) * f / gross_f
