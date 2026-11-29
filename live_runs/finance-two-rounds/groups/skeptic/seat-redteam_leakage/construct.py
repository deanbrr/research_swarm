"""Which construction fits the burst-day f05 row: a noisy copy of the label, or a view of an extra return component? (public dev data; no scores)"""
import sys
import numpy as np
from scipy import stats
z = np.load(sys.argv[1])
F = z["features"].astype(float); R = z["fwd_returns"].astype(float)
T = F.shape[0]
sp = F[:, :, 5].std(axis=1)
flag = np.zeros(T, bool)
for s in range(T):
    lo = max(0, s - 250)
    if s - lo >= 20:
        flag[s] = sp[s] > 4.0 * np.median(sp[lo:s])
b = np.where(flag)[0]; nb = np.where(~flag)[0]
# residual of the label after removing its regression on f05, per burst day
res_sd, lab_sd, fit_sd = [], [], []
for t in b:
    x = F[t, :, 5] - F[t, :, 5].mean(); y = R[t] - R[t].mean()
    beta = (x @ y) / (x @ x)
    res_sd.append((y - beta * x).std()); lab_sd.append(y.std()); fit_sd.append((beta * x).std())
res_sd, lab_sd, fit_sd = map(np.array, (res_sd, lab_sd, fit_sd))
other = R[nb].std(axis=1)
# local control: label dispersion of the nearest non-burst days (t-1, t+1), to remove slow volatility drift
loc = np.array([np.mean([R[u].std() for u in (t - 2, t - 1, t + 1, t + 2) if 0 <= u < T and not flag[u]]) for t in b])
se = lambda v: v.std(ddof=1) / np.sqrt(len(v))
print(f"H. burst days n {len(b)}: label std {lab_sd.mean()*1e4:.2f} bp (se {se(lab_sd)*1e4:.2f}) ; std of the part explained by f05 {fit_sd.mean()*1e4:.2f} bp ; residual std {res_sd.mean()*1e4:.2f} bp (se {se(res_sd)*1e4:.2f})")
print(f"H. non-burst days: label std {other.mean()*1e4:.2f} bp (se {se(other)*1e4:.2f}) ; neighbouring non-burst days of each burst: {loc.mean()*1e4:.2f} bp")
d1 = lab_sd - loc; d2 = res_sd - loc
print(f"H. paired with neighbours: burst label std minus neighbour std {d1.mean()*1e4:+.2f} bp (se {se(d1)*1e4:.2f}, t {d1.mean()/se(d1):+.2f}) ; burst residual std minus neighbour std {d2.mean()*1e4:+.2f} bp (se {se(d2)*1e4:.2f}, t {d2.mean()/se(d2):+.2f})")
print("H. reading: a noisy copy of an ordinary label predicts label std = neighbour std and residual std BELOW it; an extra next-day return component shown by f05 predicts label std ABOVE neighbour std and residual std = neighbour std")
v_extra = (lab_sd ** 2).mean() / (loc ** 2).mean() - 1
print(f"H. variance ratio burst label / neighbours - 1 = {v_extra:+.4f} ; implied corr if f05 showed that extra component exactly = {np.sqrt(max(v_extra,0)/(1+max(v_extra,0))):.3f} ; observed mean pearson 0.2520")
# time-series check: is burst-day f05 for an asset related to that asset's own past/future f05 or to the SAME day's label of other assets (cross-asset copy)?
perm = []
rng = np.random.default_rng(0)
for t in b:
    perm.append(np.corrcoef(F[t, :, 5], R[t][rng.permutation(40)])[0, 1])
perm = np.array(perm)
print(f"I. control, burst-day f05 against the label with assets permuted: mean pearson {perm.mean():+.4f} (se {se(perm):.4f})")
# is the dependence linear in the label (copy) or does it saturate? quintile means of the label by f05 quintile on burst days
q = np.zeros(5); qx = np.zeros(5)
for t in b:
    o = np.argsort(F[t, :, 5]); y = R[t] - R[t].mean()
    for i in range(5):
        q[i] += y[o[i*8:(i+1)*8]].mean(); qx[i] += F[t, o[i*8:(i+1)*8], 5].mean()
print("J. burst days, mean demeaned label by f05 quintile (bp): " + " ".join(f"{v/len(b)*1e4:+.1f}" for v in q) + " ; mean f05 by quintile: " + " ".join(f"{v/len(b):+.2f}" for v in qx))
# kurtosis / shape of the burst-day f05 row against the label row
kf = np.mean([stats.kurtosis(F[t, :, 5]) for t in b]); kl = np.mean([stats.kurtosis(R[t]) for t in b]); kn = np.mean([stats.kurtosis(F[t, :, 5]) for t in nb[::5]])
print(f"J. mean excess kurtosis of a cross-section: f05 on burst days {kf:+.3f} ; label on burst days {kl:+.3f} ; f05 on other days {kn:+.3f}")
