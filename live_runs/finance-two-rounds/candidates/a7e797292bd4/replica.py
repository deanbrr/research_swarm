"""Clean-room replica of champion e52cd0ec8099, built from the method card only."""
import numpy as np

A = 0.25
REPLAY = 48
MULT = 4.0
WIN = 250
MIN_WIN = 20
MIN_BURSTS = 10
K = 0.5

_spreads = []
_flags = []
_burst_ret = {}


def _book(v):
    v = np.asarray(v, dtype=float)
    r = np.argsort(np.argsort(v)).astype(float)
    c = r - r.mean()
    return c / np.abs(c).sum()


def _norm(b):
    b = b - b.mean()
    g = np.abs(b).sum()
    if g > 0:
        b = b / g
    return b


def _update(features_hist, returns_hist):
    t = features_hist.shape[0] - 1
    if len(_spreads) > t + 1:
        _spreads.clear()
        _flags.clear()
        _burst_ret.clear()
    for s in range(len(_spreads), t + 1):
        sp = float(np.std(features_hist[s, :, 5]))
        lo = max(0, s - WIN)
        window = _spreads[lo:s]
        flag = False
        if len(window) >= MIN_WIN:
            flag = sp > MULT * float(np.median(window))
        _spreads.append(sp)
        _flags.append(flag)
    for d in range(t):
        if _flags[d] and d not in _burst_ret:
            _burst_ret[d] = float(np.sum(_book(features_hist[d, :, 5]) * returns_hist[d]))


def positions(features_hist, returns_hist):
    t = features_hist.shape[0] - 1
    s0 = max(0, t - REPLAY)
    b = _book(features_hist[s0, :, 3])
    for s in range(s0 + 1, t + 1):
        b = (1.0 - A) * b + A * _book(features_hist[s, :, 3])
        b = _norm(b)

    _update(features_hist, returns_hist)
    if not _flags[t]:
        return b
    past = [_burst_ret[d] for d in sorted(_burst_ret) if d < t]
    if len(past) < MIN_BURSTS:
        return b
    m = float(np.mean(past))
    sign = 1.0 if m > 0 else (-1.0 if m < 0 else 0.0)
    w = (1.0 - K) * b + K * sign * _book(features_hist[t, :, 5])
    w = w - w.mean()
    g = np.abs(w).sum()
    if g > 0:
        return w / g
    return w
