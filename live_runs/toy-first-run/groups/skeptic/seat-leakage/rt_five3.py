"""skeptic.leakage red-team variant: form none fitted on train rows outside fold 3 only; clip bounds from those rows."""
import math

A_LO, A_HI = -3.259132, 2.734318
B = [0.014492677101725868, 2.0630847327528983, -0.7671710562531768, 0.31013611313480105, 0.8316350382698561]


def predict(rows):
    out = []
    for r in rows:
        a = float(r["a"]); b = float(r["b"]); c = float(r["c"])
        ac = min(max(a, A_LO), A_HI)
        out.append(B[0] + B[1] * a + B[2] * b + B[3] * a * a + B[4] * a * b)
    return out
