"""Protocol smoke test: runs a candidate over the public quarters the way the evaluator would and prints
shape/range checks only (no score is computed here; scores come from `swarm eval`)."""
import importlib.util
import sys
import time

import numpy as np

P = "<problem>/data/public/train.npz"
d = {k: np.asarray(v) for k, v in np.load(P).items()}
post = ["loss", "multiple", "add_ons", "outcome_period"]
spec = importlib.util.spec_from_file_location("cand", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
np.random.seed(0)
spec.loader.exec_module(mod)
t0 = time.time()
allp = []
for t in np.unique(d["period"]):
    if t < 20:
        continue
    hist_rows = d["period"] < t
    cur_rows = d["period"] == t
    hist = {k: v[hist_rows].copy() for k, v in d.items()}
    hide = (hist["period"] + 20) > t
    for k in ["loss", "multiple", "add_ons"]:
        hist[k] = hist[k].astype(float)
        hist[k][hide] = np.nan
    hist["outcome_period"] = np.where(hide, -1, hist["period"] + 20)
    cur = {k: v[cur_rows].copy() for k, v in d.items() if k not in post}
    p = np.asarray(mod.predict(hist, cur), dtype=float)
    assert p.shape == (cur_rows.sum(),), (p.shape, cur_rows.sum())
    assert np.all(np.isfinite(p)) and p.min() >= 0 and p.max() <= 1, (t, p)
    allp.append(p)
allp = np.concatenate(allp)
print(f"{sys.argv[1]}: {len(allp)} probabilities over periods 20-79, min {allp.min():.3f} mean {allp.mean():.3f} max {allp.max():.3f} sd {allp.std():.3f}; {time.time()-t0:.1f}s")
