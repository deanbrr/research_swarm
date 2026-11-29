"""Same pipeline fitted on train.json with y permuted (seed 20261128): target-shuffle test (skeptic.leakage variant)."""
import math

A_LO, A_HI = -3.259132, 2.734318
B = [0.36852646645787146, -0.7800740431286963, -0.15551245528129695, -0.16188397973378277, -0.019661709317930383, 1.0860562182464386]


def predict(rows):
    out = []
    for r in rows:
        a = float(r["a"]); b = float(r["b"])
        ac = min(max(a, A_LO), A_HI)
        out.append(B[0] + B[1] * a + B[2] * b + B[3] * a * a + B[4] * a * b + B[5] * math.tanh(ac))
    return out
