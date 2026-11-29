"""Skeptic variant: same four-term formula, constants fitted on train rows 0-249 only."""


def predict(rows):
    out = []
    for r in rows:
        a = r["a"]
        b = r["b"]
        out.append(-0.025157 + 2.064054 * a + -0.832328 * b + 0.882474 * a * b + 0.356194 * a * a)
    return out
