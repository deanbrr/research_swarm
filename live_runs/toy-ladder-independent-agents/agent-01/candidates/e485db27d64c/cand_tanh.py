import math


def predict(rows):
    out = []
    for r in rows:
        a = float(r["a"]); b = float(r["b"]); c = float(r["c"])
        out.append(0.0007954313983713819*1.0 + 2.7401279416247064*a + -0.7773652208331798*b + 0.30278740902928414*a*a + 0.9045548935736576*a*b + -1.1756072577124146*math.tanh(a))
    return out
