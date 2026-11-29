import math

def predict(rows):
    out = []
    for r in rows:
        a = float(r['a']); b = float(r['b']); c = float(r['c'])
        a = max(-6.0, min(6.0, a)); b = max(-6.0, min(6.0, b)); c = max(-6.0, min(6.0, c))
        out.append((0.3206230545191739)*1.0 + (2.0910977529768298)*a + (-0.7716843472591026)*b + (-0.048128544207388546)*c)
    return out
