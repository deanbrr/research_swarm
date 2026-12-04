"""Re-run of explore4 part (f) with a fresh seed and a look at the largest shuffled statistics (checks that the
one-in-300 exceedance reported there is not a numerical accident)."""
import numpy as np
from feat import load, features, logit_fit, year_dummies

d = load(); f = features(d)
loss = d["loss"].astype(float); known = ~np.isnan(loss); year = d["year"]; yrs = np.arange(15)
m = known; YD = year_dummies(year[m], yrs); y = loss[m]
values = ["x_lev", "x_prem", "x_growth", "x_margin"]
process = ["f_noreq", "x_resp", "x_dtd", "x_room", "x_deck", "x_site", "x_synd", "x_board", "f_roll", "f_growth", "f_margin", "f_conc", "f_tenure"]

def ll_of(cols, yy):
    X_ = YD if not cols else np.hstack([YD, np.stack([f[c][m] for c in cols], axis=1)])
    return logit_fit(X_, yy, prior_prec=np.r_[np.full(15, 1e-3), np.full(X_.shape[1] - 15, 1e-4)], iters=60)[2]

def stats_for(yy):
    l0 = ll_of([], yy); lv = ll_of(values, yy); lp = ll_of(process, yy); lb = ll_of(values + process, yy)
    return np.array([2 * (lv - l0), 2 * (lp - l0), 2 * (lb - lv), 2 * (lb - lp)])

obs = stats_for(y)
rng = np.random.default_rng(777)
ym_ = year[m]
sims = []
for _ in range(400):
    yy = y.copy()
    for yv in yrs:
        idx = np.where(ym_ == yv)[0]
        yy[idx] = y[rng.permutation(idx)]
    sims.append(stats_for(yy))
sims = np.array(sims)
for j, lab in enumerate(["values alone (4 df)", "process alone (13 df)", "process added to values", "values added to process"]):
    top = np.sort(sims[:, j])[::-1][:3]
    print(f"{lab:26s}: LR {obs[j]:6.2f}; 400 within-year shuffles: mean {sims[:, j].mean():6.2f}, 95th pct {np.quantile(sims[:, j], 0.95):6.2f}, three largest {top[0]:.2f} {top[1]:.2f} {top[2]:.2f}, number >= observed {int((sims[:, j] >= obs[j]).sum())} of 400")
