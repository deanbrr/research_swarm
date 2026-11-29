"""sparse quadratic OLS: a, b, ab, a^2"""


def predict(rows):
    out = []
    for r in rows:
        a = float(r["a"]); b = float(r["b"])
        p = a if a > 0.0 else 0.0
        v = 2.0443 * a - 0.7792 * b + 0.8999 * a * b + 0.2997 * a * a
        out.append(max(-900.0, min(900.0, v)))
    return out
