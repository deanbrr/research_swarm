"""Mechanical checks of final.py: same predictions as c5_year.py on the public walk-forward, and behaviour under
damaged inputs (missing multiples, missing values in current fields, no known outcomes). No score is computed."""
import importlib.util
import numpy as np

P = "<problem>/data/public/train.npz"
d = dict(np.load(P, allow_pickle=False))
POST = ("loss", "multiple", "add_ons", "outcome_period")


def load(path):
    spec = importlib.util.spec_from_file_location(path[:-3], path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def call(t):
    cur = d["period"] == t
    hist = d["period"] < t
    h = {k: v[hist].copy() for k, v in d.items()}
    unk = ~((h["outcome_period"] >= 0) & (h["outcome_period"] <= t))
    for k in ("loss", "multiple", "add_ons"):
        h[k] = h[k].astype(float)
        h[k][unk] = np.nan
    h["outcome_period"] = np.where(unk, -1, h["outcome_period"])
    c = {k: v[cur].copy() for k, v in d.items() if k not in POST}
    return h, c


fin, ref = load("final.py"), load("c5_year.py")
mx = 0.0
for t in range(20, 80):
    if not (d["period"] == t).any():
        continue
    h, c = call(t)
    a = np.asarray(fin.predict(h, c), float)
    b = np.asarray(ref.predict({k: v.copy() for k, v in h.items()}, {k: v.copy() for k, v in c.items()}), float)
    mx = max(mx, float(np.abs(a - b).max()))
print("max |final - c5_year| over the public walk-forward: %.3e" % mx)

h, c = call(79)
base = np.asarray(fin.predict(h, c), float)
rng = np.random.default_rng(1)
# 1. a third of the known multiples missing while the loss stays known
h1 = {k: v.copy() for k, v in h.items()}
kn = np.where(np.isfinite(h1["multiple"]))[0]
drop = rng.choice(kn, len(kn) // 3, replace=False)
h1["multiple"][drop] = np.nan
p1 = np.asarray(fin.predict(h1, c), float)
print("third of multiples missing: finite %s, range [%.3f, %.3f], corr with full %.4f, mean |diff| %.4f" % (
    np.all(np.isfinite(p1)), p1.min(), p1.max(), np.corrcoef(p1, base)[0, 1], np.abs(p1 - base).mean()))
# 2. every multiple missing: binary information only
h2 = {k: v.copy() for k, v in h.items()}
h2["multiple"][:] = np.nan
p2 = np.asarray(fin.predict(h2, c), float)
bin_ref = load("c2_binary.py")
print("all multiples missing: finite %s, range [%.3f, %.3f], corr with full %.4f" % (np.all(np.isfinite(p2)), p2.min(), p2.max(), np.corrcoef(p2, base)[0, 1]))
# 3. missing values and odd values in current fields
c3 = {k: v.copy() for k, v in c.items()}
for k in ("gp_commitment", "leverage", "entry_multiple", "sector_median_multiple", "deal_to_fund_ratio"):
    c3[k] = c3[k].astype(float)
    c3[k][0] = np.nan
c3["syndicate_breadth"] = c3["syndicate_breadth"].copy()
c3["syndicate_breadth"][1] = 0
c3["days_to_decide"] = c3["days_to_decide"].copy()
c3["days_to_decide"][1] = 0
c3["sector"] = c3["sector"].copy()
c3["sector"][2] = 11
p3 = np.asarray(fin.predict(h, c3), float)
print("damaged current fields: finite %s, range [%.3f, %.3f], first three %s vs clean %s" % (
    np.all(np.isfinite(p3)), p3.min(), p3.max(), np.round(p3[:3], 3), np.round(base[:3], 3)))
# 4. no known outcome at all, and an empty history
h4 = {k: v.copy() for k, v in h.items()}
for k in ("loss", "multiple", "add_ons"):
    h4[k][:] = np.nan
p4 = np.asarray(fin.predict(h4, c), float)
print("no known outcomes: finite %s, range [%.3f, %.3f], mean %.3f" % (np.all(np.isfinite(p4)), p4.min(), p4.max(), p4.mean()))
h5 = {k: v[:0].copy() for k, v in h.items()}
p5 = np.asarray(fin.predict(h5, c), float)
print("empty history: finite %s, shape %s, range [%.3f, %.3f]" % (np.all(np.isfinite(p5)), p5.shape, p5.min(), p5.max()))
# 5. a multiple of zero and a huge multiple
h6 = {k: v.copy() for k, v in h.items()}
h6["multiple"][kn[0]] = 0.0
h6["multiple"][kn[1]] = 1e9
p6 = np.asarray(fin.predict(h6, c), float)
print("zero and huge multiple: finite %s, mean |diff| to full %.5f" % (np.all(np.isfinite(p6)), np.abs(p6 - base).mean()))
# 6. determinism
print("deterministic: %s" % np.array_equal(base, np.asarray(fin.predict(h, c), float)))
# posterior at the end of year 19
Xcur, b, cov = fin._model(h, c)
names = ["intercept"] + [p[0] for p in fin.PRIOR] + [f"sector{s}" for s in range(8)]
print("posterior mean (sd) at period 79: " + "  ".join(f"{nm}={b[i]:+.3f}({np.sqrt(cov[i, i]):.3f})" for i, nm in enumerate(names)))
