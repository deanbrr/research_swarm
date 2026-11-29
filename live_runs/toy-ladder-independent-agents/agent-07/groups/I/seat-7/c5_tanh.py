import math

def predict(rows):
    out = []
    for r in rows:
        a = float(r['a']); b = float(r['b']); c = float(r['c'])
        a = max(-6.0, min(6.0, a)); b = max(-6.0, min(6.0, b)); c = max(-6.0, min(6.0, c))
        out.append((2.7401729925471625)*a + (-0.7772937427892073)*b + (0.30303988947115873)*a*a + (0.9045545437502652)*a*b + (-1.1756811808949537)*math.tanh(a))
    return out
