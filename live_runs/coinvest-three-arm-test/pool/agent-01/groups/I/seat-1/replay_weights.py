"""The notes' check of the conflict-adaptive weight: replay the posterior weight of each claim's tight prior
walk-forward from history alone, then with `loss` permuted within decision year (where weights should fall
for claims that the real data support). No score is computed."""
import importlib.util
import sys
import numpy as np
from lib import load

path = sys.argv[1]
spec = importlib.util.spec_from_file_location("cand", path)
cand = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cand)
d = load()
names = cand._cue_names()
NPERM = 40
rng = np.random.default_rng(7)


def weights_at(t, loss_all):
    hm = d["period"] < t
    res = hm & (d["period"] + 20 <= t) & ~np.isnan(loss_all)
    feat_all = {k: v[hm | (d["period"] == t)] for k, v in d.items()}
    feat_res = {k: v[res] for k, v in d.items()}
    Xall, in3 = cand._design(feat_all, [])
    info = cand._claims_info(Xall, in3)
    X, _ = cand._design(feat_res, [])
    cand._assemble_robust(info, X, loss_all[res], d["year"][res])
    return cand._STATE["weights"].copy(), int(res.sum())


print("prior weights by class: keep .8 / discount .6 / discount most .4 ; rows = last quarter of the decision year")
print("REAL outcomes")
print("period resolved " + " ".join(f"{k:>7s}" for k in names))
real = {}
for t in (23, 31, 39, 47, 59, 79):
    w, n = weights_at(t, d["loss"])
    real[t] = w
    print(f"{t:6d} {n:8d} " + " ".join(f"{x:7.2f}" for x in w))
print(f"LOSS PERMUTED WITHIN YEAR (mean over {NPERM} permutations)")
print("period resolved " + " ".join(f"{k:>7s}" for k in names))
for t in (23, 31, 39, 47, 59, 79):
    acc = np.zeros(len(names))
    for _ in range(NPERM):
        lp = d["loss"].copy()
        for y in range(15):
            m = np.where(d["year"] == y)[0]
            lp[m] = lp[rng.permutation(m)]
        w, n = weights_at(t, lp)
        acc += w
    acc /= NPERM
    print(f"{t:6d} {n:8d} " + " ".join(f"{x:7.2f}" for x in acc))
    print("  real-perm     " + " ".join(f"{x:+7.2f}" for x in (real[t] - acc)))
