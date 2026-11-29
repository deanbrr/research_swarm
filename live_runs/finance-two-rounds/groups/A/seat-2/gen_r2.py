T = open("r2_template.txt").read()
V = {}
for ref in ("R1", "R2"):
    V["r2_%s_base" % ref] = ("%s rank book, partial adjustment a=0.25, no tilt (reference)." % ref, ref, 0.0, 0)
    for k, tag in ((0.25, "k025"), (0.5, "k050"), (1.0, "k100")):
        V["r2_%s_%s" % (ref, tag)] = ("%s slow base (a=0.25); on a self-detected f05 burst day mix %.2f of the f05 rank book, sign learned from past bursts. No fit." % (ref, k), ref, k, 0)
V["r2_R1_k050_lag1"] = ("Red-team control: r2_R1_k050 using yesterday's f05 row and flag.", "R1", 0.5, 1)
V["r2_R1_k100_lag1"] = ("Red-team control: r2_R1_k100 using yesterday's f05 row and flag.", "R1", 1.0, 1)
for n, (doc, ref, k, lag) in V.items():
    with open(n + ".py", "w") as f:
        f.write(T.replace("@DOC@", doc).replace("@REF@", ref).replace("@K@", str(k)).replace("@LAG@", str(lag)))
