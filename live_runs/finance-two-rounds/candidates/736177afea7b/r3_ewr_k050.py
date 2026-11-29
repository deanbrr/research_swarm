"""A.1's online EW-ridge base (ewr_h080.py, half-life 80, ridge N*H, a=0.25, code unchanged) plus A.2's
self-calibrating f05 burst tilt k=0.5 (r2_R1_k050.py: detector 4x trailing-250 median spread, sign = mean
return of the f05 rank book over all past bursts, no tilt before 10 bursts). The base path never sees the tilt. No fit."""
import numpy as np

H = 80.0
A = 0.25
LAM = 0.5 ** (1.0 / H)
TILT = 5
K = 0.5
REL = 4.0
WINDOW = 250
MINHIST = 20
MINBURST = 10

_st = {"n": 0, "sxx": None, "sxy": None, "w": None}
_spread = []
_flag = []
_bday = []
_bret = []


def _std_rank(x):
    r = np.argsort(np.argsort(x, axis=0), axis=0).astype(float)
    r = r - r.mean(axis=0, keepdims=True)
    sd = r.std(axis=0, keepdims=True)
    return r / np.where(sd > 0, sd, 1.0)


def _book(v):
    r = np.argsort(np.argsort(v)).astype(float)
    w = r - r.mean()
    return w / np.abs(w).sum()


def _base(features_hist, returns_hist):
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


def _update(fh, rh):
    t = fh.shape[0] - 1
    if len(_spread) > t + 1:
        del _spread[:], _flag[:], _bday[:], _bret[:]
    for s in range(len(_spread), t + 1):
        sp = float(fh[s][:, TILT].std())
        lo = max(0, s - WINDOW)
        fl = False
        if s - lo >= MINHIST:
            fl = sp > REL * float(np.median(_spread[lo:s]))
        _spread.append(sp)
        _flag.append(fl)
        if fl:
            _bday.append(s)
    while len(_bret) < len(_bday) and _bday[len(_bret)] < rh.shape[0]:
        s = _bday[len(_bret)]
        _bret.append(float(_book(fh[s][:, TILT]) @ rh[s]))


def positions(features_hist, returns_hist):
    t = features_hist.shape[0] - 1
    w = _base(features_hist, returns_hist)
    _update(features_hist, returns_hist)
    if not _flag[t]:
        return w
    past = [r for d, r in zip(_bday, _bret) if d < t]
    if len(past) < MINBURST:
        return w
    m = float(np.mean(past))
    sign = 1.0 if m > 0 else (-1.0 if m < 0 else 0.0)
    w = (1.0 - K) * w + K * sign * _book(features_hist[t][:, TILT])
    w = w - w.mean()
    g = np.abs(w).sum()
    return w / g if g > 0 else w
