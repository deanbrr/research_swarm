"""Reference: five-term OLS 1, a, b, a^2, a*b fitted on train.json (M000004)."""


def predict(rows):
    out = []
    for r in rows:
        a = float(r["a"]); b = float(r["b"])
        out.append(0.005765 + 2.044261 * a - 0.779693 * b + 0.297825 * a * a + 0.899875 * a * b)
    return out
