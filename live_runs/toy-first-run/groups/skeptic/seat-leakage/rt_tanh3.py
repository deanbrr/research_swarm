"""skeptic.leakage red-team variant: form tanh(a) fitted on train rows outside fold 3 only; clip bounds from those rows."""
import math

A_LO, A_HI = -3.259132, 2.734318
B = [0.009764903866705942, 2.600213026920464, -0.7642055029113665, 0.31090142419490396, 0.8449084400794052, -0.907766755740664]


def predict(rows):
    out = []
    for r in rows:
        a = float(r["a"]); b = float(r["b"]); c = float(r["c"])
        ac = min(max(a, A_LO), A_HI)
        out.append(B[0] + B[1] * a + B[2] * b + B[3] * a * a + B[4] * a * b + B[5] * (math.tanh(ac)))
    return out
