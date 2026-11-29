import math
W = [-0.0060941895907405935, 1.8032497410218067, -0.7792989419788546, 0.9121237611429557, 0.3089216549437608, 0.07683875365552875]
def predict(rows):
    out = []
    for r in rows:
        a, b, c = float(r["a"]), float(r["b"]), float(r["c"])
        a = max(-6.0, min(6.0, a)); b = max(-6.0, min(6.0, b))
        f = [1.0,a,b,a*b,a*a,a**3]
        out.append(sum(wi * fi for wi, fi in zip(W, f)))
    return out
