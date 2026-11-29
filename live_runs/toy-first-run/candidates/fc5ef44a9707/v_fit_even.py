"""Same pipeline fitted only on even-index train rows (skeptic.leakage variant)."""
import math

A_LO, A_HI = -2.916481, 2.664166
B = [-0.04344325903008096, 2.8445476979670605, -0.8421717213515889, 0.3439072428423531, 0.8994869294113229, -1.2290907993944986]


def predict(rows):
    out = []
    for r in rows:
        a = float(r["a"]); b = float(r["b"])
        ac = min(max(a, A_LO), A_HI)
        out.append(B[0] + B[1] * a + B[2] * b + B[3] * a * a + B[4] * a * b + B[5] * math.tanh(ac))
    return out
