"""Five-term OLS plus a tanh(a) term, fitted on train.json (A.2 analysis.txt, E1 [tanh]).

The extra term is applied to a clipped to the training range of a, [-3.2591, 2.7343];
tanh is bounded, so outside the data the model reverts to the quadratic surface plus a constant.
"""
import math

A_LO, A_HI = -3.2591, 2.7343


def predict(rows):
    out = []
    for r in rows:
        a = float(r["a"]); b = float(r["b"])
        ac = min(max(a, A_LO), A_HI)
        out.append(0.000795 + 2.740128 * a - 0.777365 * b + 0.302787 * a * a
                   + 0.904555 * a * b - 1.175607 * math.tanh(ac))
    return out
