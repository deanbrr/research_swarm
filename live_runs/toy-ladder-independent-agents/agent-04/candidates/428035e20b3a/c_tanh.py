import math

def predict(rows):
    out = []
    for r in rows:
        a, b, c = r["a"], r["b"], r["c"]
        p = a if a > 0.0 else 0.0
        out.append(2.7401729925*a - 0.7772937428*b + 0.3030398895*a*a + 0.9045545438*a*b - 1.1756811809*math.tanh(a))
    return out
