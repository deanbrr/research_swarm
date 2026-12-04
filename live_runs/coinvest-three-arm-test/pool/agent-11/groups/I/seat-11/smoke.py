"""Smoke test (no score): replay the dev quarters through a candidate's predict and report
that the probabilities are usable, how many calls fell back, and the time taken."""
import importlib.util
import sys
import time
import numpy as np

path, data = sys.argv[1], sys.argv[2]
D = np.load(data)
d = {k: D[k] for k in D.files}
spec = importlib.util.spec_from_file_location("cand", path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
if hasattr(mod, "fit"):
    mod.fit({k: v.copy() for k, v in d.items()})
post = ["loss", "multiple", "add_ons", "outcome_period"]
t0 = time.time()
allp = []
bad = 0
for t in sorted(set(d["period"][(d["year"] >= 5) & (d["year"] <= 14)].tolist())):
    hm = d["period"] < t
    cm = d["period"] == t
    hist = {k: v[hm].copy() for k, v in d.items()}
    hide = ~((hist["outcome_period"] >= 0) & (hist["outcome_period"] <= t))
    for k in ("loss", "multiple", "add_ons"):
        hist[k] = hist[k].astype(float)
        hist[k][hide] = np.nan
    hist["outcome_period"] = np.where(hide, -1, hist["outcome_period"])
    cur = {k: v[cm].copy() for k, v in d.items() if k not in post}
    p = np.asarray(mod.predict(hist, cur), dtype=float)
    assert p.shape == (int(cm.sum()),), p.shape
    bad += int((~np.isfinite(p) | (p < 0) | (p > 1)).sum())
    allp.append(p)
allp = np.concatenate(allp)
print("%s: deals %d unusable %d  p min %.3f mean %.3f max %.3f sd %.3f  seconds %.1f  fallbacks %s" % (
    path, allp.shape[0], bad, allp.min(), allp.mean(), allp.max(), allp.std(), time.time() - t0,
    getattr(mod, "_FALLBACKS", "n/a")))
