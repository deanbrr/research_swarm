"""Skeptic variant: same four-term formula, constants fitted on train rows 250-499 only."""


def predict(rows):
    out = []
    for r in rows:
        a = r["a"]
        b = r["b"]
        out.append(0.038218 + 2.006746 * a + -0.717309 * b + 0.961170 * a * b + 0.224719 * a * a)
    return out
