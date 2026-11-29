import math
W = [0.0007954313983707541, 2.7401279416247055, -0.7773652208331798, 0.9045548935736588, 0.302787409029285, -1.1756072577124121]
def predict(rows):
    out = []
    for r in rows:
        a, b, c = float(r["a"]), float(r["b"]), float(r["c"])
        a = max(-6.0, min(6.0, a)); b = max(-6.0, min(6.0, b))
        f = [1.0,a,b,a*b,a*a,math.tanh(a)]
        out.append(sum(wi * fi for wi, fi in zip(W, f)))
    return out
