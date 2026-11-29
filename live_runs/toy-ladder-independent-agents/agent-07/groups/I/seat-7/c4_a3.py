import math

def predict(rows):
    out = []
    for r in rows:
        a = float(r['a']); b = float(r['b']); c = float(r['c'])
        a = max(-6.0, min(6.0, a)); b = max(-6.0, min(6.0, b)); c = max(-6.0, min(6.0, c))
        out.append((1.8035717391430923)*a + (-0.7798447411516363)*b + (0.3069788082639329)*a*a + (0.9121118172246474)*a*b + (0.07673294081045912)*a*a*a)
    return out
