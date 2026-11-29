# /// script
# dependencies = ["numpy"]
# ///
# Emits cand_blend.py: 0.5 * (five-term + tanh(a) OLS) + 0.5 * (kernel ridge on (a,b), ls=4, lam=0.03, linear kernel term), both fitted on all 500 rows.
import json, sys
import numpy as np
R = json.load(open(sys.argv[1])); n = len(R)
a, b, y = (np.array([r[k] for r in R], float) for k in "aby")
X6 = np.column_stack([np.ones(n), a, b, a*a, a*b, np.tanh(a)]); w = np.linalg.lstsq(X6, y, rcond=None)[0]
X2 = np.column_stack([a, b]); LS, LAM = 4.0, 0.03
def kern(A, B): return np.exp(-((A[:, None, :] - B[None, :, :]) ** 2).sum(-1) / (2 * LS * LS)) + A @ B.T
mu = y.mean(); al = np.linalg.solve(kern(X2, X2) + LAM * np.eye(n), y - mu)
src = f'''"""Blend: 0.5 * OLS(1,a,b,a^2,a*b,tanh(a)) + 0.5 * kernel ridge on (a,b) (RBF ls=4 + linear, ridge 0.03). Inputs a,b clipped to the training box. Constants fitted offline on train.json (500 rows)."""
import math
W = {[float(v) for v in w]!r}
MU = {float(mu)!r}
BOX = {[float(a.min()), float(a.max()), float(b.min()), float(b.max())]!r}
SA = {[float(v) for v in a]!r}
SB = {[float(v) for v in b]!r}
AL = {[float(v) for v in al]!r}


def predict(rows):
    out = []
    for r in rows:
        a = float(r["a"]); b = float(r["b"])
        ac = min(max(a, BOX[0]), BOX[1]); bc = min(max(b, BOX[2]), BOX[3])
        p1 = W[0] + W[1] * ac + W[2] * bc + W[3] * ac * ac + W[4] * ac * bc + W[5] * math.tanh(ac)
        s = MU
        for i in range({n}):
            da = ac - SA[i]; db = bc - SB[i]
            s += AL[i] * (math.exp(-(da * da + db * db) / 32.0) + ac * SA[i] + bc * SB[i])
        out.append(0.5 * p1 + 0.5 * s)
    return out
'''
open(sys.argv[2], "w").write(src)
ns = {}; exec(src, ns); pr = np.array(ns["predict"]([{"a": float(u), "b": float(v), "c": 0.0} for u, v in zip(a, b)]))
ref = 0.5 * (X6 @ w) + 0.5 * (mu + kern(X2, X2) @ al)
print(f"emitted candidate vs offline blend on the 500 fit rows: max abs diff={np.abs(pr - ref).max():.2e}; max |alpha|={np.abs(al).max():.1f}")
ext = ns["predict"]([{"a": u, "b": v, "c": 0.0} for u in (-50.0, 50.0) for v in (-50.0, 50.0)])
print("candidate at (a,b)=(+-50,+-50): " + " ".join(f"{v:+.2f}" for v in ext))
