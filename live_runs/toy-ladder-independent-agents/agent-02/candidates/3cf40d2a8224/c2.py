def predict(rows):
    out = []
    for r in rows:
        a, b, c = r["a"], r["b"], r["c"]
        out.append(0.33203297131280785*1.0 + 2.028062244011506*a + -0.79155378529541*b + 0.8923989136780546*a*b)
    return out
