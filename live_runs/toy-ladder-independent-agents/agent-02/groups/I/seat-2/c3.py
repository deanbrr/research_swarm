def predict(rows):
    out = []
    for r in rows:
        a, b, c = r["a"], r["b"], r["c"]
        out.append(0.005764645150250016*1.0 + 2.044261141138933*a + -0.7796929153054322*b + 0.8998751052128742*a*b + 0.29782499847116317*a*a)
    return out
