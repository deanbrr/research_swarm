import math

def predict(rows):
    out = []
    for r in rows:
        a, b, c = r["a"], r["b"], r["c"]
        p = a if a > 0.0 else 0.0
        out.append(1.5452377361*a - 0.7781064383*b + 0.6065824283*p*p + 0.9087833399*a*b)
    return out
