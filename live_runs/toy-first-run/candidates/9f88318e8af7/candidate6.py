"""Six-term surface y ~ 1 + a + b + a^2 + a*b + tanh(a); OLS constants fitted offline on train.json (cv2.py X0).

tanh is bounded, so no clipping constants are needed: outside the training range of a the extra term is within 1.18 of
the five-term-shaped surface.
"""
import math


def predict(rows):
    out = []
    for r in rows:
        a = float(r["a"])
        b = float(r["b"])
        out.append(0.000795 + 2.740128 * a - 0.777365 * b + 0.302787 * a * a + 0.904555 * a * b - 1.175607 * math.tanh(a))
    return out
