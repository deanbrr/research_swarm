"""Generate candidate files. usage: gen.py"""
TEMPLATE = '''"""{doc}"""

import numpy as np

REF = "{ref}"      # R1 = f03 ; R2 = z(f01) + z(f03)
MODE = "{mode}"    # "pa" partial adjustment of weights ; "ema" EMA of score before ranking
A = {a}            # adjustment speed (1 = rebuild daily, the reference)
K = {k}             # days of history replayed: smallest K with (1-A)**K < 1e-6


def _score(f):
    # f: [T, N, F] -> [T, N] cross-sectional score per day
    if REF == "R1":
        return f[:, :, 3]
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
'''
import sys
def make(name, ref, mode, a):
    doc = f"B.1 r1: {ref} book, mode={mode}, a={a}. Pure function of the last K days of features."
    with open(name, "w") as fh:
        import math; k = 1 if a >= 1 else int(math.ceil(math.log(1e-6) / math.log(1 - a)))
        fh.write(TEMPLATE.format(doc=doc, ref=ref, mode=mode, a=a, k=k))
if __name__ == "__main__":
    for ref in ("R1", "R2"):
        for a in (1.0, 0.5, 0.25, 0.1):
            make(f"pa_{ref}_a{str(a).replace('.','p')}.py", ref, "pa", a)
    for arg in sys.argv[1:]:
        ref, a = arg.split(":")
        make(f"ema_{ref}_a{a.replace('.','p')}.py", ref, "ema", float(a))
