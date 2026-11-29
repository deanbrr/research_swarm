import math

K0 = 0.000795
K1 = 2.740128
K2 = -0.777365
K3 = 0.302787
K4 = 0.904555
K5 = -1.175607
A_LO = -3.2591
A_HI = 2.7343


def predict(rows):
    out = []
    for row in rows:
        a = float(row["a"])
        b = float(row["b"])
        ac = min(max(a, A_LO), A_HI)
        pred = K0 + K1 * a + K2 * b + K3 * a * a + K4 * a * b + K5 * math.tanh(ac)
        out.append(pred)
    return out
