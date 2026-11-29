import math

def predict(rows):
    out = []
    for r in rows:
        a = float(r["a"]); b = float(r["b"]); c = float(r["c"])
        v = 0.3188 + 2.0906*a - 0.7712*b
        out.append(max(-900.0, min(900.0, v)))
    return out
