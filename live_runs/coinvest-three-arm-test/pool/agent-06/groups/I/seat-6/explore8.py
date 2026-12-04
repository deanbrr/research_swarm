"""Do the model signals drift over the decision years? Yearly means of each signal (all 773 deals),
and the trend of each yearly mean. Public table only."""
import numpy as np
import importlib.util

spec = importlib.util.spec_from_file_location("c1", "c1.py")
c1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c1)
P = "<problem>/data/public/train.npz"
d = dict(np.load(P, allow_pickle=False))
F = c1._features(d)
names = [p[0] for p in c1.PRIOR]
yr = d["year"]
print("yearly means of the signals")
print("year  n " + " ".join(f"{n[:9]:>9s}" for n in names))
M = []
for y in range(20):
    r = yr == y
    M.append(F[r].mean(axis=0))
    print(f"{y:4d} {r.sum():3d} " + " ".join(f"{v:+9.3f}" for v in M[-1]))
M = np.array(M)
print("\nsignal: overall sd | sd of yearly means | expected sd of yearly means if no drift | slope per year (t)")
for j, nm in enumerate(names):
    sd = F[:, j].std()
    ns = np.array([(yr == y).sum() for y in range(20)])
    exp = sd / np.sqrt(ns.mean())
    yy = np.arange(20) - 9.5
    sl = (yy * (M[:, j] - M[:, j].mean())).sum() / (yy ** 2).sum()
    res = M[:, j] - M[:, j].mean() - sl * yy
    se = np.sqrt((res ** 2).sum() / 18 / (yy ** 2).sum())
    print(f"{nm:11s} sd={sd:.3f}  sd(year means)={M[:, j].std():.3f}  expected={exp:.3f}  slope={sl:+.4f} (t {sl/se:+.2f})")

# the index implied by the prior means (note-backed part) by year, to see the level shift a fixed-slope model sees
bprior = np.array([p[1] for p in c1.PRIOR])
idx = (F - F.mean(axis=0)) @ bprior
print("\nprior-slope index by year (mean), and its parts for the main signals")
for y in range(20):
    r = yr == y
    parts = ((F[r] - F.mean(axis=0)) * bprior).mean(axis=0)
    print(f"{y:4d} index={idx[r].mean():+.3f} | " + " ".join(f"{names[j][:6]}={parts[j]:+.2f}" for j in range(9)))
raw = ["syndicate_breadth", "gp_commitment", "response_days", "days_to_decide", "leverage", "deal_to_fund_ratio", "entry_multiple", "sector_median_multiple"]
print("\nraw yearly medians: " + " ".join(raw))
for y in range(20):
    r = yr == y
    print(f"{y:4d} " + " ".join(f"{np.nanmedian(d[k][r].astype(float)):8.2f}" for k in raw) + f"  no_request share {np.isnan(d['response_days'][r]).mean():.2f}  first-time share {np.isnan(d['sponsor_prior_quartile'][r]).mean():.2f}")
