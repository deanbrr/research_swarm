"""B.2 r1e2: partial adjustment of weights (B.1's rule, a=0.25, K=49) with a selectable daily target shape.
REF 1 = f03 ; 2 = z(f01)+z(f03).  SHAPE "rank" (B.1's book) or "z2" (within-day z-score clipped at +-2).
Pure function of the last K days of features; returns_hist is not used."""

import numpy as np

REF = __REF__
SHAPE = "__SHAPE__"
A = 0.25
K = 49


def _zrow(x):
    sd = x.std(axis=1, keepdims=True)
    sd = np.where(sd > 0, sd, 1.0)
    return (x - x.mean(axis=1, keepdims=True)) / sd


def _score(f):
    if REF == 1:
        return f[:, :, 3]
    return _zrow(f[:, :, 1]) + _zrow(f[:, :, 3])


def _target(s):
    if SHAPE == "rank":
        w = np.argsort(np.argsort(s, axis=1), axis=1).astype(float)
    else:
        w = np.clip(_zrow(s), -2.0, 2.0)
    w = w - w.mean(axis=1, keepdims=True)
    g = np.abs(w).sum(axis=1, keepdims=True)
    return w / np.where(g > 0, g, 1.0)


def positions(features_hist, returns_hist):
    f = np.asarray(features_hist[-K:], dtype=float)
    tgt = _target(_score(f))
    w = tgt[0]
    for i in range(1, tgt.shape[0]):
        w = (1.0 - A) * w + A * tgt[i]
        w = w - w.mean()
        g = np.abs(w).sum()
        if g > 0:
            w = w / g
    return w
