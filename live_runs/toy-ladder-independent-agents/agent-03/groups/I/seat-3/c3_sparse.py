import math
def predict(rows):
    out = []
    for r in rows:
        a = float(r["a"]); b = float(r["b"]); c = float(r["c"])
        p = 0.0058 + 2.0443*a - 0.7797*b + 0.2978*a*a + 0.8999*a*b
        out.append(max(-900.0, min(900.0, p)))
    return out
