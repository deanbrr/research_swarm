import math
def predict(rows):
    out = []
    for r in rows:
        a = float(r["a"]); b = float(r["b"]); c = float(r["c"])
        p = 0.0008 + 2.7401*a - 0.7774*b + 0.3028*a*a + 0.9046*a*b - 1.1756*math.tanh(a)
        out.append(max(-900.0, min(900.0, p)))
    return out
