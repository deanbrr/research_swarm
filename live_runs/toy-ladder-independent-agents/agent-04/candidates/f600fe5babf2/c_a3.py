import math

def predict(rows):
    out = []
    for r in rows:
        a, b, c = r["a"], r["b"], r["c"]
        p = a if a > 0.0 else 0.0
        out.append(1.8035717391*a - 0.7798447412*b + 0.3069788083*a*a + 0.9121118172*a*b + 0.0767329408*a*a*a)
    return out
