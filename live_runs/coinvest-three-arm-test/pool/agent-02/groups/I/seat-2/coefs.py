"""The finalist's posterior at the first quarter of the selection split (history = the public table). Coefficients, not scores."""
import importlib.util
import numpy as np
PUB = "<problem>/data/public/train.npz"
d = dict(np.load(PUB))
spec = importlib.util.spec_from_file_location("fin", "finalist.py"); F = importlib.util.module_from_spec(spec); spec.loader.exec_module(F)
hist = {k: v.copy() for k, v in d.items()}
cur = {k: v[-5:].copy() for k, v in d.items() if k not in ("loss", "multiple", "add_ons", "outcome_period")}
cur["period"] = np.full(5, 80)
ph, pc = F._pace(hist, cur, F.PACE_WINDOW)
m = len(hist["deal_id"])
Xh = F._matrix(F._terms(hist, ph), m)
known = np.isfinite(hist["loss"])
m0 = np.array([np.log(F.RATE / (1 - F.RATE))] + [mu for _, mu, _ in F.TERMS]); sd = np.array([F.RATE_SD] + [s for _, _, s in F.TERMS])
b, cov = F._map_logit(Xh[known], hist["loss"][known], m0, 1 / sd ** 2)
names = ["const"] + [k for k, _, _ in F.TERMS]
print(f"known outcomes used: {int(known.sum())}")
print("term               prior mean  prior sd  posterior  post sd   sd of term (all 773 deals)  sd of contribution")
for i, k in enumerate(names):
    print(f"{k:18s} {m0[i]:+9.3f} {sd[i]:9.3f} {b[i]:+10.3f} {np.sqrt(cov[i, i]):8.3f} {Xh[:, i].std():12.3f} {abs(b[i]) * Xh[:, i].std():18.3f}")
eta = Xh @ b
p = 1 / (1 + np.exp(-eta))
yr = d["year"]
print("linear predictor sd (all deals):", round(float(eta.std()), 3), "; fitted p: mean", round(float(p.mean()), 3), "sd", round(float(p.std()), 3))
for lo, hi in [(0, 14), (15, 19)]:
    mm = (yr >= lo) & (yr <= hi)
    print(f"   years {lo}-{hi}: mean p {p[mm].mean():.3f} sd p {p[mm].std():.3f} min {p[mm].min():.3f} max {p[mm].max():.3f}")
