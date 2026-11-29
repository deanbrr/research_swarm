import math
W = [-0.0029500604589292163, 2.473730068625417, -0.7781144645118019, 0.9078454219995302, 0.3054085170029226, -0.7320099750120052]
def predict(rows):
    out = []
    for r in rows:
        a, b, c = float(r["a"]), float(r["b"]), float(r["c"])
        a = max(-6.0, min(6.0, a)); b = max(-6.0, min(6.0, b))
        f = [1.0,a,b,a*b,a*a,math.sin(a)]
        out.append(sum(wi * fi for wi, fi in zip(W, f)))
    return out
