"""A.1 r2: exponentially weighted ridge combination of the 12 features (within-day ranks), learned online
from the history handed in, traded by partial adjustment. No fit(); no feature, sign or weight from dev.
Half-life H=160 days, ridge = N*H, a = 0.25."""
import numpy as np

H = 160.0
A = 0.25
LAM = 0.5 ** (1.0 / H)

_st = {"n": 0, "sxx": None, "sxy": None, "w": None}


def _std_rank(x):
    # x: [N, F] -> within-day rank of each column, mean 0, sd 1
    r = np.argsort(np.argsort(x, axis=0), axis=0).astype(float)
    r = r - r.mean(axis=0, keepdims=True)
    sd = r.std(axis=0, keepdims=True)
    return r / np.where(sd > 0, sd, 1.0)


def _book(v):
    r = np.argsort(np.argsort(v)).astype(float)
    w = r - r.mean()
    return w / np.abs(w).sum()


def positions(features_hist, returns_hist):
    t = features_hist.shape[0] - 1
    N = features_hist.shape[1]
    F = features_hist.shape[2]
    if _st["n"] > t or _st["sxx"] is None:
        _st["n"] = 0
        _st["sxx"] = np.zeros((F, F))
        _st["sxy"] = np.zeros(F)
        _st["w"] = None
    ridge = N * H
    while _st["n"] <= t:
        s = _st["n"]
        if s >= 1:
            xp = _std_rank(np.asarray(features_hist[s - 1], dtype=float))
            y = np.asarray(returns_hist[s - 1], dtype=float)
            y = y - y.mean()
            _st["sxx"] = LAM * _st["sxx"] + xp.T @ xp
            _st["sxy"] = LAM * _st["sxy"] + xp.T @ y
        x = _std_rank(np.asarray(features_hist[s], dtype=float))
        if s == 0:
            f = x[:, 3]
        else:
            beta = np.linalg.solve(_st["sxx"] + ridge * np.eye(F), _st["sxy"])
            f = x @ beta
        tgt = _book(f)
        if _st["w"] is None:
            w = tgt
        else:
            w = (1.0 - A) * _st["w"] + A * tgt
            w = w - w.mean()
            g = np.abs(w).sum()
            if g > 0:
                w = w / g
        _st["w"] = w
        _st["n"] = s + 1
    return _st["w"].copy()
