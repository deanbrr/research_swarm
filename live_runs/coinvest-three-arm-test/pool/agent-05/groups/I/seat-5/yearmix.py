"""Mean predicted probability of the final candidate by decision year against the realised loss rate (a table, not a score)."""
import importlib.util
import os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
PUB = "<problem>/data/public/train.npz"
POST = ["loss", "multiple", "add_ons", "outcome_period"]
d = dict(np.load(PUB))
spec = importlib.util.spec_from_file_location("fin", os.path.join(HERE, "cands", "final_avg_sector_pruned", "candidate.py"))
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
per = d["period"]; P = np.full(len(per), np.nan); R = np.full(len(per), np.nan)
for t in range(20, 80):
    cur = per == t
    if not cur.any(): continue
    hm = per < t
    hist = {k: v[hm].copy() for k, v in d.items()}
    vis = (hist["outcome_period"] >= 0) & (hist["outcome_period"] <= t)
    for k in ("loss", "multiple", "add_ons"): hist[k] = np.where(vis, hist[k], np.nan)
    hist["outcome_period"] = np.where(vis, hist["outcome_period"], -1)
    c = {k: v[cur].copy() for k, v in d.items() if k not in POST}
    P[cur] = mod.predict(hist, c)
    R[cur] = np.nanmean(hist["loss"])
print("year  n  mean_p_final  sd_p  running_rate  realised_loss_rate")
for y in range(5, 20):
    m = d["year"] == y
    lr = d["loss"][m].mean() if y <= 14 else float("nan")
    print("%3d %3d   %.3f   %.3f   %.3f   %.3f" % (y, m.sum(), P[m].mean(), P[m].std(), R[m].mean(), lr))
ym = np.array([P[d["year"] == y].mean() - R[d["year"] == y].mean() for y in range(5, 15)])
yl = np.array([d["loss"][d["year"] == y].mean() - R[d["year"] == y].mean() for y in range(5, 15)])
print("corr over years 5-14 of (mean p - running rate) with (loss rate - running rate): %.3f" % np.corrcoef(ym, yl)[0, 1])
print("sd over years of mean p minus running rate: %.4f" % ym.std(ddof=1))
