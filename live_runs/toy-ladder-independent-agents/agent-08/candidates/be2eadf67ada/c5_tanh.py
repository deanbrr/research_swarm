import math

def predict(rows):
    out = []
    for r in rows:
        a = float(r["a"]); b = float(r["b"]); c = float(r["c"])
        v = 2.74*a - 0.777*b + 0.303*a*a + 0.905*a*b - 1.176*math.tanh(a)
        out.append(max(-900.0, min(900.0, v)))
    return out
