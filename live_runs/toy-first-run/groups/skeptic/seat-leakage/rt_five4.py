"""skeptic.leakage red-team variant: form none fitted on train rows outside fold 4 only; clip bounds from those rows."""
import math

A_LO, A_HI = -2.916481, 2.734318
B = [-0.005645399321105731, 2.0322075337121883, -0.7784695249721238, 0.29762766365684223, 0.9539407204806788]


def predict(rows):
    out = []
    for r in rows:
        a = float(r["a"]); b = float(r["b"]); c = float(r["c"])
        ac = min(max(a, A_LO), A_HI)
        out.append(B[0] + B[1] * a + B[2] * b + B[3] * a * a + B[4] * a * b)
    return out
