"""Dry run of a candidate over the public table, the way the evaluator calls it. NO SCORE IS COMPUTED:
only shape/finite checks, timing, fallback count, the spread of the probabilities and the fitted coefficients."""
import importlib.util
import sys
import time
import numpy as np
from lib import load

path = sys.argv[1]
y0 = int(sys.argv[2]) if len(sys.argv) > 2 else 5
y1 = int(sys.argv[3]) if len(sys.argv) > 3 else 19
spec = importlib.util.spec_from_file_location("cand", path)
cand = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cand)
d = load()
POST = ("loss", "multiple", "add_ons", "outcome_period")
t0 = time.time()
tr = {k: v.copy() for k, v in d.items()}
if hasattr(cand, "fit"):
    cand.fit(tr)
names = cand._cue_names()
show = {20, 28, 40, 59, 79}
for t in sorted(set(d["period"].tolist())):
    yr = t // 4
    if yr < y0 or yr > y1:
        continue
    hm = d["period"] < t
    cm = d["period"] == t
    hist = {k: v[hm].copy() for k, v in d.items()}
    late = hist["outcome_period"] > t
    pend = (hist["outcome_period"] < 0) | late
    for k in ("loss", "multiple", "add_ons"):
        hist[k] = np.where(pend, np.nan, hist[k])
    hist["outcome_period"] = np.where(pend, -1, hist["outcome_period"])
    cur = {k: v[cm].copy() for k, v in d.items() if k not in POST}
    out = np.asarray(cand.predict(hist, cur), float)
    assert out.shape == (cm.sum(),), (out.shape, cm.sum())
    assert np.all(np.isfinite(out)) and out.min() >= 0 and out.max() <= 1
    if t in show:
        a, b = cand._STATE["last"]
        known = int((~np.isnan(hist["loss"])).sum())
        print(f"period {t} (year {yr}) resolved={known} n_cur={cm.sum()} p range [{out.min():.3f},{out.max():.3f}] mean {out.mean():.3f}")
        print("   a=%+.3f " % a + " ".join(f"{k}:{b[j]:+.3f}" for j, k in enumerate(names)))
        w = cand._STATE.get("weights")
        if w is not None:
            print("   tight weights: " + " ".join(f"{k}:{w[j]:.2f}" for j, k in enumerate(names)))
        if len(b) > len(names):
            print("   extra coefs:", np.round(b[len(names):len(names) + 8], 3))
print("fallbacks:", cand._STATE["fallbacks"], "seconds: %.1f" % (time.time() - t0))
