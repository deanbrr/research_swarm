"""Mechanical run of final.py at selection-split sizes: the public table followed by a shifted copy of itself
(years 20-39) with made-up outcomes for the rows that have none. Checks calls, range and time only."""
import importlib.util, time
import numpy as np

P = "<problem>/data/public/train.npz"
d = dict(np.load(P, allow_pickle=False))
spec = importlib.util.spec_from_file_location("final", "final.py")
fin = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fin)
rng = np.random.default_rng(7)
n = len(d["deal_id"])
e = {}
for k, v in d.items():
    v2 = v.copy()
    if k == "year":
        v2 = v2 + 20
    if k == "period":
        v2 = v2 + 80
    if k == "deal_id":
        v2 = v2 + n
    e[k] = np.concatenate([v, v2])
# made-up outcomes wherever missing (mechanics only)
mult = e["multiple"].astype(float)
miss = np.isnan(mult)
mult[miss] = np.exp(rng.logistic(0.3, 0.34, miss.sum()))
e["multiple"] = mult
e["loss"] = (mult < 1).astype(float)
e["add_ons"] = np.where(np.isnan(e["add_ons"]), 1.0, e["add_ons"])
e["outcome_period"] = e["period"] + 20
POST = ("loss", "multiple", "add_ons", "outcome_period")
t0 = time.time()
lo, hi, calls, bad = 1.0, 0.0, 0, 0
for t in range(80, 128):
    cur = e["period"] == t
    if not cur.any():
        continue
    hist = e["period"] < t
    h = {k: v[hist].copy() for k, v in e.items()}
    unk = h["outcome_period"] > t
    for k in ("loss", "multiple", "add_ons"):
        h[k] = h[k].astype(float)
        h[k][unk] = np.nan
    h["outcome_period"] = np.where(unk, -1, h["outcome_period"])
    c = {k: v[cur].copy() for k, v in e.items() if k not in POST}
    p = np.asarray(fin.predict(h, c), float)
    assert p.shape == (int(cur.sum()),)
    bad += int((~np.isfinite(p) | (p < 0) | (p > 1)).sum())
    lo, hi = min(lo, float(p.min())), max(hi, float(p.max()))
    calls += 1
    if t in (80, 127):
        print(f"period {t}: history rows {int(hist.sum())}, known outcomes {int((~unk).sum())}, current {int(cur.sum())}")
print(f"calls {calls}, unusable {bad}, min p {lo:.4f}, max p {hi:.4f}, seconds {time.time()-t0:.2f}")
