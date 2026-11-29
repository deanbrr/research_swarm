def predict(rows):
    out = []
    for r in rows:
        a = float(r["a"]); b = float(r["b"]); c = float(r["c"])
        out.append(-0.006094189590740201*1.0 + 1.8032497410218065*a + -0.779298941978855*b + 0.3089216549437608*a*a + 0.9121237611429565*a*b + 0.07683875365552845*a*a*a)
    return out
