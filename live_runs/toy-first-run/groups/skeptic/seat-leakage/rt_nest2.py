"""skeptic.leakage red-team variant: form tanh(a) fitted on train rows outside fold 2 only; clip bounds from those rows."""
import math

A_LO, A_HI = -3.259132, 2.734318
B = [-0.059641963083207676, 2.76463359699688, -0.7807118738509807, 0.3207596017695602, 0.9039270462704592, -1.2650268115455405]


def predict(rows):
    out = []
    for r in rows:
        a = float(r["a"]); b = float(r["b"]); c = float(r["c"])
        ac = min(max(a, A_LO), A_HI)
        out.append(B[0] + B[1] * a + B[2] * b + B[3] * a * a + B[4] * a * b + B[5] * (math.tanh(ac)))
    return out
