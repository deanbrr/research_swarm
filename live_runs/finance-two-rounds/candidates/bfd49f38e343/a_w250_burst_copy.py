"""Adaptive net-of-cost book selection. Each feature's rank book is judged on its trailing
net return (gross minus 10 bp x its own turnover) over the last WINDOW completed days, past days only.
Variant: WINDOW=250 BURST=True EXTRA_LAG=0."""
import numpy as np

WINDOW = 250
BURST = True        # add the f05 burst-day book as one more book under the same rule
EXTRA_LAG = 0    # red-team control: 1 = judge books on labels one day staler than available
MINHIST = 60
COST = 0.0010
TMIN = 1.0
REL = 4.0
MEDWIN = 250

_g = []      # per completed day: gross return of each book
_to = []     # per completed day: turnover of each book
_books = []  # book matrix of each day seen so far [K, N]
_prev = [None]


def _book(v):
    r = np.argsort(np.argsort(v)).astype(float)
    w = r - r.mean()
    return w / np.abs(w).sum()


def _is_burst(fh, s):
    lo = max(0, s - MEDWIN)
    if s - lo < 20:
        return False
    past = fh[lo:s, :, 5].std(axis=1)
    return fh[s][:, 5].std() > REL * np.median(past)


def _day_books(fh, s):
    F = fh.shape[2]
    b = [_book(fh[s][:, k]) for k in range(F)]
    if BURST:
        b.append(_book(fh[s][:, 5]) if _is_burst(fh, s) else np.zeros(fh.shape[1]))
    return np.array(b)


def positions(features_hist, returns_hist):
    features_hist = np.array(features_hist, dtype=float, copy=True)
    returns_hist = np.array(returns_hist, dtype=float, copy=True)
    t = features_hist.shape[0] - 1
    N = features_hist.shape[1]
    while len(_books) <= t:
        s = len(_books)
        _books.append(_day_books(features_hist, s))
        if s >= 1:
            _to.append(np.abs(_books[s] - _books[s - 1]).sum(axis=1))
        else:
            _to.append(np.abs(_books[0]).sum(axis=1))
    while len(_g) < t:
        s = len(_g)
        _g.append(_books[s] @ returns_hist[s])
    hi = t - EXTRA_LAG
    lo = max(0, hi - WINDOW)
    n = hi - lo
    w = None
    if n >= MINHIST:
        g = np.array(_g[lo:hi])
        to = np.array(_to[lo:hi])
        sign = np.sign(g.mean(axis=0))
        net = g * sign - COST * to
        sd = net.std(axis=0)
        tn = np.where(sd > 0, net.mean(axis=0) / np.where(sd > 0, sd, 1.0) * np.sqrt(n), 0.0)
        wt = np.maximum(0.0, tn - TMIN) * sign
        if np.abs(wt).sum() > 0:
            w = wt @ _books[t]
            w = w - w.mean()
            a = np.abs(w).sum()
            w = w / a if a > 1e-12 else None
    if w is None:
        w = _prev[0] if _prev[0] is not None else np.zeros(N)
    _prev[0] = w
    return w
