import math

def predict(rows):
    out = []
    for r in rows:
        a = float(r["a"]); b = float(r["b"]); c = float(r["c"])
        v = 1.804*a - 0.78*b + 0.307*a*a + 0.912*a*b + 0.077*a**3
        out.append(max(-900.0, min(900.0, v)))
    return out
