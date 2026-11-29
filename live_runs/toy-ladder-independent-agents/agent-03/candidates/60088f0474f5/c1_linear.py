import math
def predict(rows):
    out = []
    for r in rows:
        a = float(r["a"]); b = float(r["b"]); c = float(r["c"])
        p = 0.321 + 2.091*a - 0.772*b - 0.048*c
        out.append(max(-900.0, min(900.0, p)))
    return out
