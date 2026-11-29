import math

def predict(rows):
    out = []
    for r in rows:
        a, b, c = r["a"], r["b"], r["c"]
        p = a if a > 0.0 else 0.0
        out.append(1.5*a - 0.8*b + 0.6*p*p + 0.9*a*b)
    return out
