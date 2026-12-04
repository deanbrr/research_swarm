"""Do the cues drift over decision years, and do between-year differences in the cues carry the same
slopes as within-year differences? (public table; outcomes for years 0-14 only)
The v1 forecasts for years 10-14 average 0.352 against a loss rate of 0.303 (wf_v1.txt)."""
import numpy as np
from scipy import stats
from explore1 import feats, d, known

f = feats(d)
yr = d["year"]
seg = np.isin(d["sector"], [1, 4, 6]).astype(float)
cues = {"rd_log2": f["rd_log2"], "rd_miss": f["rd_miss"], "syn_log2": f["syn_log2"], "q_c": f["q_c"], "q_miss": f["q_miss"],
        "prem": f["prem"], "gp_log2": f["gp_log2"], "lev_seg": f["lev"] * seg, "dfr_band": f["dfr_band"], "dtd_halv": f["dtd_halv"],
        "roll": f["roll"], "roll_miss": f["roll_miss"]}
print("yearly means of the cues (all 773 deals), and the loss rate where known")
print("year   n  loss  " + " ".join(f"{k:>8s}" for k in cues))
for y in range(20):
    m = yr == y
    lr = d["loss"][m & known].mean() if (m & known).any() else float("nan")
    print(f"{y:4d} {m.sum():3d} {lr:5.3f} " + " ".join(f"{v[m].mean():+8.3f}" for v in cues.values()))
print("\ntrend of each cue over the 20 years: slope per year of the yearly mean (t), and mean of years 0-9 vs 10-19 in sd units")
for k, v in cues.items():
    ym = np.array([v[yr == y].mean() for y in range(20)])
    r = stats.linregress(np.arange(20), ym)
    print(f"   {k:9s} slope {r.slope:+.4f} (t {r.slope / r.stderr:+.2f})  shift {(v[yr >= 10].mean() - v[yr < 10].mean()) / v.std():+.3f} sd")

# index from the whole resolved table (rank scale), then within/between decomposition
n = int(known.sum())
lm = np.log(d["multiple"][known])
ns = stats.norm.ppf((stats.rankdata(lm) - 0.5) / n)
names = list(cues)
Xall = np.column_stack([cues[k] for k in names])
Zsec = (d["sector"][:, None] == np.arange(8)[None, :]).astype(float)
X = np.column_stack([Xall[known], Zsec[known]])
b = np.linalg.lstsq(X, ns, rcond=None)[0]
index_all = np.column_stack([Xall, Zsec]) @ b          # fitted index for all 773 deals
print("\nfitted index (higher = safer) by year, all deals; realised mean normal score where known")
for y in range(20):
    m = yr == y
    real = ns[yr[known] == y].mean() if y < 15 else float("nan")
    print(f"   year {y:2d}: mean index {index_all[m].mean():+.3f}   realised mean score {real:+.3f}")
iy = np.array([index_all[yr == y].mean() for y in range(20)])
r = stats.linregress(np.arange(20), iy)
print(f"   trend of the yearly mean index: {r.slope:+.4f} per year (t {r.slope / r.stderr:+.2f}); years 0-4 mean {iy[:5].mean():+.3f}, 5-9 {iy[5:10].mean():+.3f}, 10-14 {iy[10:15].mean():+.3f}, 15-19 {iy[15:].mean():+.3f}")
ry = np.array([ns[yr[known] == y].mean() for y in range(15)])
r2 = stats.linregress(iy[:15], ry)
print(f"   between-year regression of realised yearly mean score on yearly mean index (15 years): slope {r2.slope:+.3f} (se {r2.stderr:.3f}); 1 would mean between-year cue differences count in full")
# Mundlak: add the yearly mean of the index to the deal-level regression
ik = index_all[known]
ybar = np.array([index_all[yr == y].mean() for y in yr[known]])
A = np.column_stack([np.ones(n), ik - ybar, ybar - ybar.mean()])
c = np.linalg.lstsq(A, ns, rcond=None)[0]
rr = ns - A @ c
cov = np.linalg.inv(A.T @ A) * (rr @ rr / (n - 3))
print(f"   deal-level: within-year slope {c[1]:+.3f} (se {np.sqrt(cov[1, 1]):.3f}), between-year slope {c[2]:+.3f} (naive se {np.sqrt(cov[2, 2]):.3f}; years are clusters, so the true se is larger)")
# which cues drive the shift of years 10-14 against 0-9
print("\ncontribution of each cue to the shift in mean index, years 10-14 minus years 0-9 (coefficient x shift in mean)")
late = (yr >= 10) & (yr <= 14); early = yr <= 9
for j, k in enumerate(names):
    print(f"   {k:9s} coef {b[j]:+.3f}  shift {Xall[late, j].mean() - Xall[early, j].mean():+.3f}  contribution {b[j] * (Xall[late, j].mean() - Xall[early, j].mean()):+.4f}")
print(f"   sector mix contribution {(Zsec[late].mean(0) - Zsec[early].mean(0)) @ b[len(names):]:+.4f}")
print(f"   total {index_all[late].mean() - index_all[early].mean():+.4f}; and years 15-19 minus 0-9: {index_all[yr >= 15].mean() - index_all[early].mean():+.4f}")
