"""rounded: 1.5a - 0.8b + 0.9ab + 0.6 max(a,0)^2"""


def predict(rows):
    out = []
    for r in rows:
        a = float(r["a"]); b = float(r["b"])
        p = a if a > 0.0 else 0.0
        v = 1.5 * a - 0.8 * b + 0.9 * a * b + 0.6 * p * p
        out.append(max(-900.0, min(900.0, v)))
    return out
