import math

def predict(rows):
    out = []
    for r in rows:
        a = float(r["a"]); b = float(r["b"]); c = float(r["c"])
        v = 0.0186 + 2.0399*a - 0.7734*b + 0.042*c + 0.2975*a*a + 0.0097*b*b - 0.022*c*c + 0.9074*a*b + 0.0199*a*c - 0.0411*b*c
        out.append(max(-900.0, min(900.0, v)))
    return out
