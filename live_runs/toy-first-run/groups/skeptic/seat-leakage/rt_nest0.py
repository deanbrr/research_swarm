"""skeptic.leakage red-team variant: form tanh(a) fitted on train rows outside fold 0 only; clip bounds from those rows."""
import math

A_LO, A_HI = -3.259132, 2.734318
B = [0.028224884567243494, 2.8007137220309426, -0.7863568586117313, 0.3064772174014774, 0.9222303382814483, -1.289702169156317]


def predict(rows):
    out = []
    for r in rows:
        a = float(r["a"]); b = float(r["b"]); c = float(r["c"])
        ac = min(max(a, A_LO), A_HI)
        out.append(B[0] + B[1] * a + B[2] * b + B[3] * a * a + B[4] * a * b + B[5] * (math.tanh(ac)))
    return out
