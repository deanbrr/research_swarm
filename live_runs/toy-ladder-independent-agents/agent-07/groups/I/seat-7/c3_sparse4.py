import math

def predict(rows):
    out = []
    for r in rows:
        a = float(r['a']); b = float(r['b']); c = float(r['c'])
        a = max(-6.0, min(6.0, a)); b = max(-6.0, min(6.0, b)); c = max(-6.0, min(6.0, c))
        out.append((2.0442705243397)*a + (-0.7791757576980858)*b + (0.2996532298170488)*a*a + (0.8998704355158904)*a*b)
    return out
