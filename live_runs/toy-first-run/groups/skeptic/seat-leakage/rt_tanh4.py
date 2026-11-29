"""skeptic.leakage red-team variant: form tanh(a) fitted on train rows outside fold 4 only; clip bounds from those rows."""
import math

A_LO, A_HI = -2.916481, 2.734318
B = [-0.005724688003989081, 2.6118986662585777, -0.7783069819361359, 0.29710385996023225, 0.9523693220984542, -0.9723643485482296]


def predict(rows):
    out = []
    for r in rows:
        a = float(r["a"]); b = float(r["b"]); c = float(r["c"])
        ac = min(max(a, A_LO), A_HI)
        out.append(B[0] + B[1] * a + B[2] * b + B[3] * a * a + B[4] * a * b + B[5] * (math.tanh(ac)))
    return out
