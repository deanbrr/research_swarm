import math
def predict(rows):
    out = []
    for r in rows:
        a = float(r["a"]); b = float(r["b"]); c = float(r["c"])
        p = -0.0061 + 1.8032*a - 0.7793*b + 0.3089*a*a + 0.9121*a*b + 0.0768*a*a*a
        out.append(max(-900.0, min(900.0, p)))
    return out
