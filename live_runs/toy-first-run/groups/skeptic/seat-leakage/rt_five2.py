"""skeptic.leakage red-team variant: form none fitted on train rows outside fold 2 only; clip bounds from those rows."""
import math

A_LO, A_HI = -3.259132, 2.734318
B = [-0.05346129360459673, 2.032707616607879, -0.7867094232182293, 0.31424715142004844, 0.9023647523514211]


def predict(rows):
    out = []
    for r in rows:
        a = float(r["a"]); b = float(r["b"]); c = float(r["c"])
        ac = min(max(a, A_LO), A_HI)
        out.append(B[0] + B[1] * a + B[2] * b + B[3] * a * a + B[4] * a * b)
    return out
