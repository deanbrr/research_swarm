"""Functional test of a candidate file on the public table (no scoring): modes, timing, edge cases."""
import importlib.util, sys, time
import numpy as np
P = "<problem>/data/public/train.npz"
d = dict(np.load(P))
spec = importlib.util.spec_from_file_location("cand", sys.argv[1]); c = importlib.util.module_from_spec(spec); spec.loader.exec_module(c)
OUT = ("loss", "multiple", "add_ons", "outcome_period")
def view(t):
    h = {k: v[d["period"] < t].copy() for k, v in d.items()}
    late = h["period"] + 20 > t
    for k in ("loss", "multiple", "add_ons"):
        h[k] = np.where(late, np.nan, h[k])
    h["outcome_period"] = np.where(late, -1, h["outcome_period"])
    cur = {k: v[d["period"] == t].copy() for k, v in d.items() if k not in OUT}
    return h, cur
t0 = time.time()
for t in (20, 21, 40, 59, 79):
    h, cur = view(t)
    p = np.asarray(c.predict(h, cur))
    print(f"period {t}: known={int(np.isfinite(h['loss']).sum())} n={len(p)} p min/mean/max = {p.min():.3f} {p.mean():.3f} {p.max():.3f} finite={np.all(np.isfinite(p))}")
print("time for 5 calls: %.2fs" % (time.time() - t0))
if hasattr(c, "_mode"):
    k = np.isfinite(d["loss"])
    a, b = c._mode(c._design(d)[k], d["loss"][k], d["multiple"][k])
    print("full-table mode: a=%+.3f " % a + " ".join(f"{n}={v:+.3f}" for n, v in zip(c._NAMES, b)))
    # edge cases: multiple unknown for some known losses, NaN in never-missing fields, a single current deal
    h, cur = view(79)
    h["multiple"][:50] = np.nan
    cur["leverage"] = cur["leverage"].astype(float); cur["leverage"][0] = np.nan
    cur["gp_commitment"][1] = np.nan
    p = np.asarray(c.predict(h, cur)); print("edge: finite", np.all(np.isfinite(p)), "range", p.min().round(3), p.max().round(3))
    one = {k: v[:1] for k, v in cur.items()}
    print("single deal:", np.asarray(c.predict(h, one)))
    h0 = {k: v[:0] for k, v in h.items()}
    print("empty history:", np.asarray(c.predict(h0, one)))
    fa, fb = c._fallback(c._design(d)[k], d["loss"][k]); print("fallback intercept %+.3f" % fa)
