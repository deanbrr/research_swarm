"""B.2 construction study. Frozen forecast REF (1 = f03; 2 = z(f01)+z(f03)); no smoothing.
SHAPE: rank | z2 | z3 | tb8.  VOL: divide by trailing vol.  BETA: remove book beta to equal-weight market.
Risk estimates use returns_hist only (last WINDOW rows, dropping LAG most recent rows); fallback when
fewer than MIN_ROWS rows: no risk adjustment."""

import numpy as np

REF = 2
SHAPE = "rank"
VOL = False
BETA = False
LAG = 0
WINDOW = 500
MIN_ROWS = 60


def _z(x):
    s = x.std()
    if s <= 0:
        return np.zeros_like(x)
    return (x - x.mean()) / s


def _score(today):
    if REF == 1:
        return today[:, 3].astype(float)
    return _z(today[:, 1].astype(float)) + _z(today[:, 3].astype(float))


def _shape(s):
    n = s.shape[0]
    if SHAPE == "rank":
        r = np.argsort(np.argsort(s)).astype(float)
        return r - r.mean()
    if SHAPE == "z2":
        return np.clip(_z(s), -2.0, 2.0)
    if SHAPE == "z3":
        return np.clip(_z(s), -3.0, 3.0)
    order = np.argsort(s)
    w = np.zeros(n)
    w[order[:8]] = -1.0
    w[order[-8:]] = 1.0
    return w


def positions(features_hist, returns_hist):
    w = _shape(_score(features_hist[-1]))
    w = w - w.mean()
    rows = returns_hist.shape[0] - LAG
    if (VOL or BETA) and rows >= MIN_ROWS:
        h = np.asarray(returns_hist[max(0, rows - WINDOW):rows], dtype=float)
        if VOL:
            w = w / h.std(axis=0)
            w = w - w.mean()
        if BETA:
            m = h.mean(axis=1)
            mc = m - m.mean()
            b = (h - h.mean(axis=0)).T.dot(mc) / mc.dot(mc)
            bt = b - b.mean()
            w = w - w.dot(bt) / bt.dot(bt) * bt
    g = np.abs(w).sum()
    if g <= 0:
        return np.zeros(w.shape[0])
    return w / g
