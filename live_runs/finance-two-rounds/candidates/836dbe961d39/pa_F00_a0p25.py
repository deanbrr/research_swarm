"""B.1 r2e2: F00 null book (only the column differs from pa_R1_a0p25.py), mode=pa, a=0.25. Pure function of the last K days of features."""

import numpy as np

REF = "F00"     # R1 = f03 ; R2 = z(f01) + z(f03) ; F00 = f00 (null feature of M000086)
MODE = "pa"    # "pa" partial adjustment of weights ; "ema" EMA of score before ranking
A = 0.25            # adjustment speed (1 = rebuild daily, the reference)
K = 49             # days of history replayed: smallest K with (1-A)**K < 1e-6


def _score(f):
    # f: [T, N, F] -> [T, N] cross-sectional score per day
    if REF == "R1":
        return f[:, :, 3]
    if REF == "F00":
        return f[:, :, 0]
    out = np.zeros(f.shape[:2])
    for k in (1, 3):
        x = f[:, :, k]
        sd = x.std(axis=1, keepdims=True)
        sd = np.where(sd > 0, sd, 1.0)
        out = out + (x - x.mean(axis=1, keepdims=True)) / sd
    return out


def _rank_book(s):
    # s: [T, N] -> rank minus mean rank, gross 1, per day
    r = np.argsort(np.argsort(s, axis=1), axis=1).astype(float)
    w = r - r.mean(axis=1, keepdims=True)
    return w / np.abs(w).sum(axis=1, keepdims=True)


def positions(features_hist, returns_hist):
    f = np.asarray(features_hist[-K:], dtype=float)
    s = _score(f)
    if MODE == "ema":
        s = (s - s.mean(axis=1, keepdims=True)) / np.where(s.std(axis=1, keepdims=True) > 0, s.std(axis=1, keepdims=True), 1.0)
        e = s[0]
        for i in range(1, s.shape[0]):
            e = (1.0 - A) * e + A * s[i]
        return _rank_book(e[None, :])[0]
    tgt = _rank_book(s)
    w = tgt[0]
    for i in range(1, tgt.shape[0]):
        w = (1.0 - A) * w + A * tgt[i]
        w = w - w.mean()
        g = np.abs(w).sum()
        if g > 0:
            w = w / g
    return w
