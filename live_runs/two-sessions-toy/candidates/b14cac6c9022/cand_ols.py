"""OLS on a, b, c. Constants fitted offline on the 500 public training rows (terms.py)."""


def predict(rows):
    return [0.320623 + 2.091098 * r["a"] - 0.771684 * r["b"] - 0.048129 * r["c"] for r in rows]
