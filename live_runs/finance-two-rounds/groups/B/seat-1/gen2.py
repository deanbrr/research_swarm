"""Stage r1e2 generator. usage: gen2.py name ref mode shape param"""
import sys
TEMPLATE = '''"""{doc}"""

import numpy as np

REF = "{ref}"       # R1 = f03 ; R2 = z(f01) + z(f03)
MODE = "{mode}"     # "pa" partial adjustment (stateless replay) ; "band" no-trade band (state + replay fallback)
SHAPE = "{shape}"   # "rank" rank minus mean rank ; "z2" within-day z-score clipped at 2
P = {p}             # pa: adjustment speed a ; band: half-width b in weight units
K = {k}             # days of history replayed

_st = {{"n": -1, "w": None}}


def _score(f):
    if REF == "R1":
        return f[:, :, 3]
    out = np.zeros(f.shape[:2])
    for k in (1, 3):
        x = f[:, :, k]
        sd = x.std(axis=1, keepdims=True)
        sd = np.where(sd > 0, sd, 1.0)
        out = out + (x - x.mean(axis=1, keepdims=True)) / sd
    return out


def _book(s):
    if SHAPE == "rank":
        w = np.argsort(np.argsort(s, axis=1), axis=1).astype(float)
    else:
        sd = s.std(axis=1, keepdims=True)
        sd = np.where(sd > 0, sd, 1.0)
        w = np.clip((s - s.mean(axis=1, keepdims=True)) / sd, -2.0, 2.0)
    w = w - w.mean(axis=1, keepdims=True)
    g = np.abs(w).sum(axis=1, keepdims=True)
    return w / np.where(g > 0, g, 1.0)


def _norm(w):
    w = w - w.mean()
    g = np.abs(w).sum()
    return w / g if g > 0 else w


def _step(w, tgt):
    if MODE == "pa":
        return _norm((1.0 - P) * w + P * tgt)
    return _norm(np.clip(w, tgt - P, tgt + P))


def positions(features_hist, returns_hist):
    n = features_hist.shape[0]
    if MODE == "band" and _st["w"] is not None and n == _st["n"] + 1:
        tgt = _book(_score(np.asarray(features_hist[-1:], dtype=float)))[0]
        w = _step(_st["w"], tgt)
    else:
        tgt = _book(_score(np.asarray(features_hist[-K:], dtype=float)))
        w = tgt[0]
        for i in range(1, tgt.shape[0]):
            w = _step(w, tgt[i])
    _st["n"] = n
    _st["w"] = w
    return w
'''
name, ref, mode, shape, p = sys.argv[1:6]
k = 49 if mode == "pa" else 250
with open(name, "w") as fh:
    fh.write(TEMPLATE.format(doc="B.1 r1e2: %s book, mode=%s, shape=%s, param=%s." % (ref, mode, shape, p), ref=ref, mode=mode, shape=shape, p=p, k=k))
