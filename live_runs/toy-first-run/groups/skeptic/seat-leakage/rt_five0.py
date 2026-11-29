"""skeptic.leakage red-team variant: form none fitted on train rows outside fold 0 only; clip bounds from those rows."""
import math

A_LO, A_HI = -3.259132, 2.734318
B = [0.040074413732805236, 2.0412306015432224, -0.7875378204818927, 0.2931917575206864, 0.9153495523794222]


def predict(rows):
    out = []
    for r in rows:
        a = float(r["a"]); b = float(r["b"]); c = float(r["c"])
        ac = min(max(a, A_LO), A_HI)
        out.append(B[0] + B[1] * a + B[2] * b + B[3] * a * a + B[4] * a * b)
    return out
