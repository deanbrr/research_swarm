"""Same pipeline fitted only on odd-index train rows (skeptic.leakage variant)."""
import math

A_LO, A_HI = -3.259132, 2.734318
B = [0.04431902464415257, 2.695797581438467, -0.7202873857480225, 0.26997251977416825, 0.923595856319289, -1.1973738523359378]


def predict(rows):
    out = []
    for r in rows:
        a = float(r["a"]); b = float(r["b"])
        ac = min(max(a, A_LO), A_HI)
        out.append(B[0] + B[1] * a + B[2] * b + B[3] * a * a + B[4] * a * b + B[5] * math.tanh(ac))
    return out
