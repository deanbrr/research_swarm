"""A.1 r2e2: EW-ridge base (BASE="ewr": 12 within-day-ranked features, half-life 80, ridge N*H) or the incumbent
forecast (BASE="f03"), held by partial adjustment a=0.25; on a self-detected f05 burst day mix K of the signed f05
rank book (A.2's tilt, M000108: 4x trailing-250 median spread, sign = mean past burst return, 10 bursts minimum).
No fit(); state rebuilt from day 0 by a catch-up loop, so a cold call equals the incremental run."""
import numpy as np

BASE = "ewr"
H = 80.0
A = 0.25
K = 0.0
REL = 4.0
WINDOW = 250
MINHIST = 20
MINBURST = 10
LAM = 0.5 ** (1.0 / H)

_st = {"n": 0}


def _std_rank(x):
    r = np.argsort(np.argsort(x, axis=0), axis=0).astype(float)
    r = r - r.mean(axis=0, keepdims=True)
    sd = r.std(axis=0, keepdims=True)
    return r / np.where(sd > 0, sd, 1.0)


def _book(v):
    r = np.argsort(np.argsort(v)).astype(float)
    w = r - r.mean()
    return w / np.abs(w).sum()


def _norm(w):
    w = w - w.mean()
    g = np.abs(w).sum()
    return w / g if g > 0 else w


def positions(features_hist, returns_hist):
    t = features_hist.shape[0] - 1
    N = features_hist.shape[1]
    F = features_hist.shape[2]
    if _st["n"] > t or _st["n"] == 0:
        _st.update(n=0, sxx=np.zeros((F, F)), sxy=np.zeros(F), w=None, out=None,
                   spread=[], bsum=0.0, bcnt=0, pend=None)
    ridge = N * H
    while _st["n"] <= t:
        s = _st["n"]
        if s >= 1:
            y = np.asarray(returns_hist[s - 1], dtype=float)
            if BASE == "ewr":
                xp = _std_rank(np.asarray(features_hist[s - 1], dtype=float))
                yc = y - y.mean()
                _st["sxx"] = LAM * _st["sxx"] + xp.T @ xp
                _st["sxy"] = LAM * _st["sxy"] + xp.T @ yc
            if _st["pend"] is not None:          # yesterday was a flagged day: its f05 rank book return is now known
                _st["bsum"] += float(_st["pend"] @ y)
                _st["bcnt"] += 1
                _st["pend"] = None
        fs = np.asarray(features_hist[s], dtype=float)
        if BASE == "f03" or s == 0:
            f = fs[:, 3]
        else:
            beta = np.linalg.solve(_st["sxx"] + ridge * np.eye(F), _st["sxy"])
            beta[3] += float(np.sqrt((beta ** 2).sum()))   # prior toward the incumbent forecast
            f = _std_rank(fs) @ beta
        tgt = _book(f)
        w = tgt if _st["w"] is None else _norm((1.0 - A) * _st["w"] + A * tgt)
        _st["w"] = w
        out = w
        # burst detector on today's f05 row against the previous WINDOW spreads
        sp = float(fs[:, 5].std())
        past = _st["spread"][-WINDOW:]
        flag = len(past) >= MINHIST and sp > REL * float(np.median(past))
        _st["spread"].append(sp)
        if flag:
            b5 = _book(fs[:, 5])
            if K > 0 and _st["bcnt"] >= MINBURST and _st["bsum"] != 0.0:
                sign = 1.0 if _st["bsum"] > 0 else -1.0
                out = _norm((1.0 - K) * w + K * sign * b5)
            _st["pend"] = b5
        _st["out"] = out
        _st["n"] = s + 1
    return _st["out"].copy()
