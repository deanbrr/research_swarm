import math

def predict(rows):
    out = []
    for r in rows:
        a = float(r["a"]); b = float(r["b"]); c = float(r["c"])
        v = 2.4737*a - 0.7781*b + 0.3054*a*a + 0.9078*a*b - 0.732*math.sin(a) - 0.003
        out.append(max(-900.0, min(900.0, v)))
    return out
