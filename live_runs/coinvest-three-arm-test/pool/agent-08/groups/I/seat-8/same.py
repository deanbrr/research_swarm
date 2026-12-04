import sys, importlib.util
import numpy as np
d = np.load("<problem>/data/public/train.npz")
T = {k: d[k] for k in d.files}
def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
a = load(sys.argv[1], "a"); b = load(sys.argv[2], "b")
for m in (a, b):
    if hasattr(m, "fit"): m.fit({k: v.copy() for k, v in T.items()})
post = ("loss", "multiple", "add_ons", "outcome_period"); mx = 0.0
for per in sorted(set(T["period"][T["year"] >= 5])):
    hm = T["period"] < per; cm = T["period"] == per
    hist = {k: v[hm].copy() for k, v in T.items()}
    opn = hist["outcome_period"]; hidden = (opn > per) | (opn < 0)
    for k in ("loss", "multiple", "add_ons"):
        x = hist[k].astype(float); x[hidden] = np.nan; hist[k] = x
    cur = {k: v[cm].copy() for k, v in T.items() if k not in post}
    pa = np.asarray(a.predict({k: v.copy() for k, v in hist.items()}, {k: v.copy() for k, v in cur.items()})); pb = np.asarray(b.predict(hist, cur))
    mx = max(mx, float(np.abs(pa - pb).max()))
print("max abs difference in probabilities over periods 20..79:", mx)
