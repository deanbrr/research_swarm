"""Smoke test: runs a candidate's predict for a few quarters of the public table and prints the range of its output.
No outcomes of the scored deals are compared with the output: this is not a score."""
import importlib.util, sys, time
import numpy as np
PUB = "<problem>/data/public/train.npz"
d = dict(np.load(PUB))
POST = ["loss", "multiple", "add_ons", "outcome_period"]
def call(mod, t):
    h = d["period"] < t; c = d["period"] == t
    hist = {k: v[h].copy() for k, v in d.items()}
    op = hist["outcome_period"]
    hide = (op < 0) | (op > t)
    for k in ["loss", "multiple", "add_ons"]:
        hist[k] = np.where(hide, np.nan, hist[k])
    hist["outcome_period"] = np.where(hide, -1, op)
    cur = {k: v[c].copy() for k, v in d.items() if k not in POST}
    return np.asarray(mod.predict(hist, cur), float), int((~hide).sum())
for path in sys.argv[1:]:
    spec = importlib.util.spec_from_file_location("cand", path); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    t0 = time.time(); out = []
    for t in [20, 21, 40, 59, 79]:
        p, nk = call(mod, t)
        out.append(f"t={t} known={nk} n={len(p)} p in [{p.min():.3f},{p.max():.3f}] mean {p.mean():.3f} finite={bool(np.isfinite(p).all())}")
    print(path.split('/')[-1], f"({time.time()-t0:.2f}s)"); print("   " + "\n   ".join(out))
