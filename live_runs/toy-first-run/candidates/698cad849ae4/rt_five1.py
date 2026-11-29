"""skeptic.leakage red-team variant: form none fitted on train rows outside fold 1 only; clip bounds from those rows."""
import math

A_LO, A_HI = -3.259132, 2.726343
B = [0.03599511566126993, 2.051122617368205, -0.7801908806110962, 0.27308937661594546, 0.896107043332155]


def predict(rows):
    out = []
    for r in rows:
        a = float(r["a"]); b = float(r["b"]); c = float(r["c"])
        ac = min(max(a, A_LO), A_HI)
        out.append(B[0] + B[1] * a + B[2] * b + B[3] * a * a + B[4] * a * b)
    return out
