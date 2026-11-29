"""Reference only (red-team comparison): linear y ~ 1 + a + b, OLS constants from lin.py."""


def predict(rows):
    return [0.318753 + 2.090563 * float(r["a"]) - 0.771193 * float(r["b"]) for r in rows]
