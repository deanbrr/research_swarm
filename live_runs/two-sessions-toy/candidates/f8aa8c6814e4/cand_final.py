"""y = k0 + k1*a + k2*b + k3*a*b + k4*a^2. OLS constants fitted offline on the 500 public training rows (step3.py)."""


def predict(rows):
    out = []
    for r in rows:
        a = r["a"]
        b = r["b"]
        out.append(0.005765 + 2.044261 * a - 0.779693 * b + 0.899875 * a * b + 0.297825 * a * a)
    return out
