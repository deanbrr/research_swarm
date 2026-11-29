import math

def predict(rows):
    out = []
    for r in rows:
        a, b, c = r["a"], r["b"], r["c"]
        p = a if a > 0.0 else 0.0
        out.append(2.0442705243*a - 0.7791757577*b + 0.2996532298*a*a + 0.8998704355*a*b)
    return out
