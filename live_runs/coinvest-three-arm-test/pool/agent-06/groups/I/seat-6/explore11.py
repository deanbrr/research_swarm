"""Year-level candidates for the vintage shock (15 known years): deal count, market multiple level and change.
Public table only."""
import numpy as np
from scipy import stats

P = "<problem>/data/public/train.npz"
d = dict(np.load(P, allow_pickle=False))
known = ~np.isnan(d["loss"])
yr = d["year"]
lr = np.array([d["loss"][(yr == y)].mean() for y in range(15)])
lm = np.array([np.log(d["multiple"][(yr == y)]).mean() for y in range(15)])
cnt = np.array([(yr == y).sum() for y in range(20)], float)
sm = np.array([d["sector_median_multiple"][yr == y].mean() for y in range(20)])
# sector-adjusted market level: mean over deals of (sector median - that sector's all-year mean)
secmean = np.array([d["sector_median_multiple"][d["sector"] == s].mean() for s in range(8)])
adj = np.array([(d["sector_median_multiple"][yr == y] - secmean[d["sector"][yr == y]]).mean() for y in range(20)])
dadj = np.r_[np.nan, np.diff(adj)]
lev = np.array([d["leverage"][yr == y].mean() for y in range(20)])
synd = np.array([np.log2(d["syndicate_breadth"][yr == y]).mean() for y in range(20)])
print("year count adj_level d_adj  loss_rate mean_logmult")
for y in range(20):
    print(y, int(cnt[y]), f"{adj[y]:+.2f}", f"{dadj[y]:+.2f}", (f"{lr[y]:.3f} {lm[y]:+.3f}" if y < 15 else "pending"))
for name, v in (("deal count", cnt), ("market level (sector-adjusted)", adj), ("change in market level", dadj), ("mean leverage", lev), ("mean log2 syndicate", synd)):
    ok = ~np.isnan(v[:15])
    r1, p1 = stats.pearsonr(v[:15][ok], lr[ok])
    r2, p2 = stats.pearsonr(v[:15][ok], lm[ok])
    print(f"{name:32s} corr with year loss rate {r1:+.3f} (p={p1:.3f}); with year mean log multiple {r2:+.3f} (p={p2:.3f}); n={ok.sum()}")
# lag structure of the year loss rate
for lag in (1, 2, 3, 5, 6):
    print(f"autocorrelation of year mean log multiple at lag {lag}: {np.corrcoef(lm[:-lag], lm[lag:])[0,1]:+.3f} (n={15-lag})")
