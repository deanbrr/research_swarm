import math
W = [0.005764645150250016, 2.044261141138933, -0.7796929153054322, 0.8998751052128742, 0.29782499847116317]
def predict(rows):
    out = []
    for r in rows:
        a, b, c = float(r["a"]), float(r["b"]), float(r["c"])
        a = max(-6.0, min(6.0, a)); b = max(-6.0, min(6.0, b))
        f = [1.0,a,b,a*b,a*a]
        out.append(sum(wi * fi for wi, fi in zip(W, f)))
    return out
