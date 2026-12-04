"""Mechanical smoke test of a candidate: runs the walk-forward calls on the public table and checks shape,
range and time. It prints no score (scores come only from `swarm eval`)."""
import sys, time, importlib.util
import numpy as np

P = "<problem>/data/public/train.npz"
path = sys.argv[1]
show = len(sys.argv) > 2
spec = importlib.util.spec_from_file_location("cand", path)
cand = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cand)
d = dict(np.load(P, allow_pickle=False))
POST = ("loss", "multiple", "add_ons", "outcome_period")
if hasattr(cand, "fit"):
    cand.fit({k: v.copy() for k, v in d.items()})
t0 = time.time()
lo, hi, nbad, ncalls = 1.0, 0.0, 0, 0
for t in range(20, 80):          # years 5..19 (15..19 exercise the larger history)
    cur = d["period"] == t
    if not cur.any():
        continue
    hist = d["period"] < t
    h = {k: v[hist].copy() for k, v in d.items()}
    unk = ~((h["outcome_period"] >= 0) & (h["outcome_period"] <= t))
    for k in ("loss", "multiple", "add_ons"):
        h[k] = h[k].astype(float)
        h[k][unk] = np.nan
    h["outcome_period"] = np.where(unk, -1, h["outcome_period"])
    c = {k: v[cur].copy() for k, v in d.items() if k not in POST}
    p = np.asarray(cand.predict(h, c), float)
    assert p.shape == (int(cur.sum()),), p.shape
    nbad += int((~np.isfinite(p) | (p < 0) | (p > 1)).sum())
    lo, hi = min(lo, float(p.min())), max(hi, float(p.max()))
    ncalls += 1
    if show and t in (20, 40, 59, 79):
        print(f"period {t}: known outcomes {int((~unk).sum())}, n current {int(cur.sum())}, p range [{p.min():.3f}, {p.max():.3f}], mean {p.mean():.3f}")
print(f"calls {ncalls}, unusable {nbad}, min p {lo:.4f}, max p {hi:.4f}, seconds {time.time()-t0:.1f}")
