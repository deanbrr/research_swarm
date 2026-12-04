"""Checks on the final candidate (no scoring): identical probabilities to c16 on the public walk-forward,
finite output when a field is unexpectedly NaN, an unseen sector code, or no outcome is known yet."""
import importlib.util

import numpy as np

PUB = "<problem>/data/public/train.npz"
POST = ["loss", "multiple", "add_ons", "outcome_period"]


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def views(d, t):
    per = d["period"]
    cur = per == t
    hm = per < t
    hist = {k: v[hm].copy() for k, v in d.items()}
    vis = (hist["outcome_period"] >= 0) & (hist["outcome_period"] <= t)
    for k in ("loss", "multiple", "add_ons"):
        hist[k] = np.where(vis, hist[k], np.nan)
    hist["outcome_period"] = np.where(vis, hist["outcome_period"], -1)
    c = {k: v[cur].copy() for k, v in d.items() if k not in POST}
    return hist, c


d = dict(np.load(PUB))
a = load("cands/final_avg_sector_pruned/candidate.py", "fin")
b = load("cands/c16_avg_sector_pruned/candidate.py", "c16")
mx = 0.0
for t in range(20, 80):
    if not (d["period"] == t).any():
        continue
    h, c = views(d, t)
    pa = np.asarray(a.predict(h, c), dtype=float)
    pb = np.asarray(b.predict({k: v.copy() for k, v in h.items()}, {k: v.copy() for k, v in c.items()}), dtype=float)
    mx = max(mx, float(np.abs(pa - pb).max()))
print("max abs difference final vs c16 over public quarters 20-79: %.3e" % mx)

h, c = views(d, 79)
for fld in ["leverage", "gp_commitment", "deal_to_fund_ratio", "entry_multiple", "sector_median_multiple"]:
    c2 = {k: v.copy() for k, v in c.items()}
    c2[fld] = c2[fld].astype(float)
    c2[fld][0] = np.nan
    p = np.asarray(a.predict({k: v.copy() for k, v in h.items()}, c2), dtype=float)
    print("NaN in current %-24s -> finite %s, in [0,1] %s, p[0]=%.3f" % (fld, bool(np.all(np.isfinite(p))), bool((p.min() >= 0) and (p.max() <= 1)), p[0]))
c2 = {k: v.copy() for k, v in c.items()}
c2["sector"][0] = 9
p = np.asarray(a.predict({k: v.copy() for k, v in h.items()}, c2), dtype=float)
print("unseen sector code -> finite %s p[0]=%.3f" % (bool(np.all(np.isfinite(p))), p[0]))
c2 = {k: v.copy() for k, v in c.items()}
c2["entry_multiple"] = c2["entry_multiple"].astype(float)
c2["entry_multiple"][0] = 0.0
p = np.asarray(a.predict({k: v.copy() for k, v in h.items()}, c2), dtype=float)
print("entry multiple 0 -> finite %s p[0]=%.3f" % (bool(np.all(np.isfinite(p))), p[0]))
h0, c0 = views(d, 3)
p = np.asarray(a.predict(h0, c0), dtype=float)
print("no outcome known (quarter 3): n hist %d, finite %s, p range [%.3f, %.3f]" % (len(h0["deal_id"]), bool(np.all(np.isfinite(p))), p.min(), p.max()))
h1 = {k: v[:0].copy() for k, v in h0.items()}
p = np.asarray(a.predict(h1, c0), dtype=float)
print("empty history: finite %s, p range [%.3f, %.3f]" % (bool(np.all(np.isfinite(p))), p.min(), p.max()))
p1 = np.asarray(a.predict(*views(d, 79)), dtype=float)
p2 = np.asarray(a.predict(*views(d, 79)), dtype=float)
print("deterministic on repeat: %s" % bool(np.array_equal(p1, p2)))
