"""Plain reference: OLS of y on 1, a, b fitted on train.json (B.2 ledger reference point)."""


def predict(rows):
    return [0.318753 + 2.090563 * r["a"] - 0.771193 * r["b"] for r in rows]
