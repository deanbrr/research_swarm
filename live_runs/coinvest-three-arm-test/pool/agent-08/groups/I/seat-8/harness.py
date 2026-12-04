"""Local smoke test: replays the evaluator's call pattern on the public table. Prints NO scores:
only run status, probability ranges and the mean probability per decision year."""
import sys, importlib.util, time
import numpy as np
path = sys.argv[1]
d = np.load("<problem>/data/public/train.npz")
T = {k: d[k] for k in d.files}
spec = importlib.util.spec_from_file_location("cand", path); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
t0 = time.time()
if hasattr(mod, "fit"): mod.fit({k: v.copy() for k, v in T.items()})
post = ("loss", "multiple", "add_ons", "outcome_period")
lo_year, hi_year = int(sys.argv[2]) if len(sys.argv) > 2 else 5, int(sys.argv[3]) if len(sys.argv) > 3 else 14
allp = []; yrs = []
for per in sorted(set(T["period"][(T["year"] >= lo_year) & (T["year"] <= hi_year)])):
    hm = T["period"] < per; cm = T["period"] == per
    hist = {k: v[hm].copy() for k, v in T.items()}
    opn = hist["outcome_period"]; hidden = (opn > per) | (opn < 0)
    for k in ("loss", "multiple", "add_ons"):
        a = hist[k].astype(float); a[hidden] = np.nan; hist[k] = a
    op = hist["outcome_period"].copy(); op[hidden] = -1; hist["outcome_period"] = op
    cur = {k: v[cm].copy() for k, v in T.items() if k not in post}
    p = np.asarray(mod.predict(hist, cur), dtype=float)
    assert p.shape == (cm.sum(),) and np.all(np.isfinite(p)) and p.min() >= 0 and p.max() <= 1, (per, p)
    allp.append(p); yrs.append(T["year"][cm])
allp = np.concatenate(allp); yrs = np.concatenate(yrs)
print("ok calls done in %.1fs; n=%d; p min %.3f max %.3f mean %.3f sd %.3f" % (time.time() - t0, len(allp), allp.min(), allp.max(), allp.mean(), allp.std()))
print("mean p by year:", " ".join("%d:%.3f" % (y, allp[yrs == y].mean()) for y in sorted(set(yrs))))
print("sd of p by year:", " ".join("%d:%.3f" % (y, allp[yrs == y].std()) for y in sorted(set(yrs))))
