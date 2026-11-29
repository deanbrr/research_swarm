"""Five-term surface y ~ 1 + a + b + a^2 + a*b; OLS constants fitted offline on train.json (cv.py)."""


def predict(rows):
    out = []
    for r in rows:
        a = float(r["a"])
        b = float(r["b"])
        out.append(0.005765 + 2.044261 * a - 0.779693 * b + 0.297825 * a * a + 0.899875 * a * b)
    return out
