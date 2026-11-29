"""Same pipeline fitted only on train rows 0-249 (skeptic.leakage variant)."""
import math

A_LO, A_HI = -2.916481, 2.734318
B = [-0.03426258703652623, 2.8184200252995373, -0.8105772251059528, 0.36348407394853055, 0.8868202287804743, -1.2695440350645866]


def predict(rows):
    out = []
    for r in rows:
        a = float(r["a"]); b = float(r["b"])
        ac = min(max(a, A_LO), A_HI)
        out.append(B[0] + B[1] * a + B[2] * b + B[3] * a * a + B[4] * a * b + B[5] * math.tanh(ac))
    return out
