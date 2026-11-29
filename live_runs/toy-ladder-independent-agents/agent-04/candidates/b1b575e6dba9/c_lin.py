import math

def predict(rows):
    out = []
    for r in rows:
        a, b, c = r["a"], r["b"], r["c"]
        p = a if a > 0.0 else 0.0
        out.append(0.3206230545 + 2.0910977530*a - 0.7716843473*b - 0.0481285442*c)
    return out
