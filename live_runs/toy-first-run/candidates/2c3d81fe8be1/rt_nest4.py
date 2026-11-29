"""skeptic.leakage red-team variant: form tanh(2a) fitted on train rows outside fold 4 only; clip bounds from those rows."""
import math

A_LO, A_HI = -2.916481, 2.734318
B = [-0.005031398335254428, 2.3988562464752827, -0.7774970210597394, 0.2981269817132226, 0.9528596266575711, -0.5134686951016787]


def predict(rows):
    out = []
    for r in rows:
        a = float(r["a"]); b = float(r["b"]); c = float(r["c"])
        ac = min(max(a, A_LO), A_HI)
        out.append(B[0] + B[1] * a + B[2] * b + B[3] * a * a + B[4] * a * b + B[5] * (math.tanh(2 * ac)))
    return out
