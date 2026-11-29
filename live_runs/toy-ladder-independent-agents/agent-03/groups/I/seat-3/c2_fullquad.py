import math
def predict(rows):
    out = []
    for r in rows:
        a = float(r["a"]); b = float(r["b"]); c = float(r["c"])
        p = 0.019 + 2.04*a - 0.773*b + 0.042*c + 0.297*a*a + 0.01*b*b - 0.022*c*c + 0.907*a*b + 0.02*a*c - 0.041*b*c
        out.append(max(-900.0, min(900.0, p)))
    return out
