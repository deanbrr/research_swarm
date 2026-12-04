"""Smoke test of a candidate on the public table: runs the call sequence, checks shape/finiteness/timing.
Computes NO score (scores come only from `swarm eval`)."""
import importlib.util
import sys
import time

import numpy as np

path = sys.argv[1]
first_year = int(sys.argv[2]) if len(sys.argv) > 2 else 5
last_year = int(sys.argv[3]) if len(sys.argv) > 3 else 14
d = np.load("<problem>/data/public/train.npz")
T = {k: d[k] for k in d.files}
post = ("loss", "multiple", "add_ons", "outcome_period")
spec = importlib.util.spec_from_file_location("cand", path)
mod = importlib.util.module_from_spec(spec)
np.random.seed(0)
t0 = time.time()
spec.loader.exec_module(mod)
if hasattr(mod, "fit"):
    mod.fit({k: v.copy() for k, v in T.items()})
allp = []
calls = 0
for t in sorted(set(T["period"].tolist())):
    yr = t // 4
    if yr < first_year or yr > last_year:
        continue
    hist_rows = T["period"] < t
    cur_rows = T["period"] == t
    H = {k: v[hist_rows].copy() for k, v in T.items()}
    known = (T["period"][hist_rows] + 20) <= t
    for k in ("loss", "multiple", "add_ons"):
        H[k] = np.where(known, H[k], np.nan)
    H["outcome_period"] = np.where(known, T["period"][hist_rows] + 20, -1)
    C = {k: v[cur_rows].copy() for k, v in T.items() if k not in post}
    p = np.asarray(mod.predict(H, C), dtype=float)
    assert p.shape == (cur_rows.sum(),), (p.shape, cur_rows.sum())
    assert np.all(np.isfinite(p)) and p.min() >= 0 and p.max() <= 1, (t, p)
    allp.append(p)
    calls += 1
allp = np.concatenate(allp)
print(f"{path}: calls={calls} deals={len(allp)} p min={allp.min():.3f} mean={allp.mean():.3f} max={allp.max():.3f} sd={allp.std():.3f} time={time.time() - t0:.1f}s")
