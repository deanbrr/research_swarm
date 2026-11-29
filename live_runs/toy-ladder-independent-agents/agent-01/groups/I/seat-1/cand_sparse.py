def predict(rows):
    out = []
    for r in rows:
        a = float(r["a"]); b = float(r["b"]); c = float(r["c"])
        out.append(0.005764645150249855*1.0 + 2.0442611411389304*a + -0.7796929153054318*b + 0.2978249984711625*a*a + 0.8998751052128755*a*b)
    return out
