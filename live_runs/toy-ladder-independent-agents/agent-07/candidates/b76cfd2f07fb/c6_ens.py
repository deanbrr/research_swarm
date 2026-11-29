import math

def predict(rows):
    out = []
    for r in rows:
        a = float(r['a']); b = float(r['b']); c = float(r['c'])
        a = max(-6.0, min(6.0, a)); b = max(-6.0, min(6.0, b)); c = max(-6.0, min(6.0, c))
        out.append((2.1466885274292107)*a + (-0.778462597969056)*b + (0.30488793712500223)*a*a + (0.9082353129119489)*a*b + (0.01918323520261478)*a*a*a + (-0.2939202952237384)*math.tanh(a) + (-0.18291923845689997)*math.sin(a) + (0.07216336802298234)*a*abs(a))
    return out
