"""Same pipeline fitted only on train rows 250-499 (skeptic.leakage variant)."""
import math

A_LO, A_HI = -3.259132, 2.726343
B = [0.03861255738807818, 2.6252549566597443, -0.7326256786484183, 0.22737054079460384, 0.9680441908953209, -1.0495664512893552]


def predict(rows):
    out = []
    for r in rows:
        a = float(r["a"]); b = float(r["b"])
        ac = min(max(a, A_LO), A_HI)
        out.append(B[0] + B[1] * a + B[2] * b + B[3] * a * a + B[4] * a * b + B[5] * math.tanh(ac))
    return out
