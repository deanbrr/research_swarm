"""OLS on a, b, ab, max(a,0)^2"""


def predict(rows):
    out = []
    for r in rows:
        a = float(r["a"]); b = float(r["b"])
        p = a if a > 0.0 else 0.0
        v = 1.5452 * a - 0.7781 * b + 0.9088 * a * b + 0.6066 * p * p
        out.append(max(-900.0, min(900.0, v)))
    return out
