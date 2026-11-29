import math
W = [0.3206230545191739, 2.0910977529768298, -0.7716843472591026, -0.048128544207388546]
def predict(rows):
    out = []
    for r in rows:
        a, b, c = float(r["a"]), float(r["b"]), float(r["c"])
        a = max(-6.0, min(6.0, a)); b = max(-6.0, min(6.0, b))
        f = [1.0,a,b,c]
        out.append(sum(wi * fi for wi, fi in zip(W, f)))
    return out
