"""Recon part 3: f05 burst days, long lead/lag profile of f01/f03, returns-only predictability, IC co-movement.
Usage: python recon3.py <train.npz>. Descriptive statistics of the public dev data; none is an evaluator score."""
import sys
import numpy as np
from scipy import stats

d = np.load(sys.argv[1], allow_pickle=False)
X = d["features"].astype(np.float64)
R = d["fwd_returns"].astype(np.float64)
T, N, F = X.shape
Rd = R - R.mean(1, keepdims=True)


def rank_rows(a):
    return stats.rankdata(a, axis=1)


def daily_ic(a, b):
    ra, rb = rank_rows(a), rank_rows(b)
    ra -= ra.mean(1, keepdims=True)
    rb -= rb.mean(1, keepdims=True)
    return (ra * rb).sum(1) / np.sqrt((ra * ra).sum(1) * (rb * rb).sum(1))


def ms(ic):
    return ic.mean(), ic.mean() / ic.std(ddof=1) * np.sqrt(len(ic))


print("== A f05 BURST DAYS ==")
s5 = X[:, :, 5].std(1)
print("per-day cross-sectional std of f05, percentiles: " + " ".join(f"p{p}={np.percentile(s5, p):.3f}" for p in (1, 25, 50, 75, 90, 94, 95, 97, 99)) + f" max={s5.max():.3f}")
burst = s5 > 3.0
print(f"days with xs std of f05 > 3: {int(burst.sum())} of {T} ({burst.mean():.4f}); days with xs std between 1.5 and 3: {int(((s5 > 1.5) & (s5 <= 3)).sum())}")
print(f"xs std of f05 on burst days: mean={s5[burst].mean():.3f} min={s5[burst].min():.3f} max={s5[burst].max():.3f}; on other days: mean={s5[~burst].mean():.3f} max={s5[~burst].max():.3f}; ratio of means={s5[burst].mean()/s5[~burst].mean():.2f}")
idx = np.where(burst)[0]
gaps = np.diff(idx)
print(f"first burst day={idx[0]}, last={idx[-1]}; gaps between burst days: min={gaps.min()} median={np.median(gaps):.0f} max={gaps.max()}; consecutive pairs={int((gaps == 1).sum())}")
print("burst days per 250-day block: " + str([int(burst[a:a + 250].sum()) for a in range(0, T, 250)]))
print("burst day indices (first 30): " + " ".join(str(i) for i in idx[:30]))
ic5 = daily_ic(X[:, :, 5], R)
a, b = ic5[burst], ic5[~burst]
print(f"label IC of f05 (daily Spearman) on burst days: mean={a.mean():+.4f} t={ms(a)[1]:+.1f} n={len(a)}; on other days: mean={b.mean():+.4f} t={ms(b)[1]:+.1f} n={len(b)}")
z5 = (X[:, :, 5] - X[:, :, 5].mean(1, keepdims=True)) / X[:, :, 5].std(1, keepdims=True)
print(f"pooled Pearson corr of f05 with demeaned fwd return: raw={np.corrcoef(X[:, :, 5].ravel(), Rd.ravel())[0,1]:+.5f}; after per-day z-scoring of f05={np.corrcoef(z5.ravel(), Rd.ravel())[0,1]:+.5f}")
print(f"share of the pooled sum of squares of raw f05 that sits on burst days = {(X[burst, :, 5]**2).sum() / (X[:, :, 5]**2).sum():.4f}")
mk = R.mean(1)
xs = R.std(1)
print(f"burst days vs other days: mean |market fwd return| {np.abs(mk[burst]).mean():.5f} vs {np.abs(mk[~burst]).mean():.5f}; mean xs dispersion of fwd returns {xs[burst].mean():.5f} vs {xs[~burst].mean():.5f}")
print("xs std of other features on burst days / on other days: " + " ".join(f"f{k:02d} {X[burst, :, k].std(1).mean()/X[~burst, :, k].std(1).mean():.3f}" for k in range(F) if k != 5))
print("label IC of other features on burst days (mean, n=%d): " % burst.sum() + " ".join(f"f{k:02d} {daily_ic(X[burst, :, k], R[burst]).mean():+.4f}" for k in (1, 3, 6)))
pb = np.zeros(T, bool); pb[1:] = burst[:-1]
print(f"P(burst at t | burst at t-1) = {(burst[1:] & burst[:-1]).sum()/burst[:-1].sum():.4f} vs unconditional {burst.mean():.4f}")
ks = stats.kstest(z5[~burst].ravel(), "norm")
print(f"per-day z-scored f05 on non-burst days: excess kurtosis={stats.kurtosis(z5[~burst].ravel()):.3f}; on burst days: excess kurtosis={stats.kurtosis(z5[burst].ravel()):.3f}")

print("\n== B LONG LEAD/LAG PROFILE: mean daily Spearman of feature[t] with fwd_returns[t+h] ==")
hs = (-126, -63, -42, -21, -10, -5, -1, 0, 1, 5, 10, 21, 42, 63, 126)
for k in (1, 3, 5, 6):
    out = []
    for h in hs:
        if h >= 0:
            a, b = X[: T - h, :, k], R[h:]
        else:
            a, b = X[-h:, :, k], R[: T + h]
        m, t = ms(daily_ic(a, b))
        out.append(f"h={h:+d}:{m:+.4f}")
    print(f"f{k:02d}  " + " ".join(out))

print("\n== C RETURNS-ONLY PREDICTABILITY: mean daily Spearman of trailing mean return (window W ending with the return realised on day t) with fwd_returns[t] ==")
cs = np.vstack([np.zeros((1, N)), np.cumsum(R, 0)])
for W in (1, 5, 21, 63, 126, 252):
    past = cs[W:T] - cs[0 : T - W]          # row j = sum R[j .. j+W-1], known at close of day j+W
    lab = R[W:]
    ic = daily_ic(past, lab)
    f1 = X[W:, :, 1]
    # residualise trailing return on f01 within day
    pa = past - past.mean(1, keepdims=True); fa = f1 - f1.mean(1, keepdims=True)
    res = pa - (pa * fa).sum(1, keepdims=True) / (fa * fa).sum(1, keepdims=True) * fa
    icr = daily_ic(res, lab)
    half = len(ic) // 2
    print(f"W={W:3d}: IC={ic.mean():+.4f} (t={ms(ic)[1]:+.1f}, n={len(ic)}); first half {ic[:half].mean():+.4f}, second half {ic[half:].mean():+.4f}; after residualising on f01: IC={icr.mean():+.4f} (t={ms(icr)[1]:+.1f}); Spearman with f01 (mean daily) = {daily_ic(past, f1).mean():+.4f}; own rank autocorr lag1 = {daily_ic(past[1:], past[:-1]).mean():.4f}")

print("\n== D CO-MOVEMENT OF DAILY LABEL ICs (correlation matrix of the daily IC series of f01, f03, f05, f06) ==")
ics = np.array([daily_ic(X[:, :, k], R) for k in (1, 3, 5, 6)])
C = np.corrcoef(ics)
for i, k in enumerate((1, 3, 5, 6)):
    print(f"f{k:02d}  " + " ".join(f"{C[i, j]:+.3f}" for j in range(4)) + f"   daily IC std={ics[i].std():.4f} lag-1 autocorr of daily IC={np.corrcoef(ics[i][1:], ics[i][:-1])[0,1]:+.4f}")
print(f"expected daily IC std under no cross-sectional structure = {1/np.sqrt(N-1):.4f}")

print("\n== E PER-ASSET HETEROGENEITY OF THE f01 / f03 / f05 RELATION (time-series Spearman corr of feature with demeaned fwd return, per asset) ==")
for k in (1, 3, 5):
    c = np.array([stats.spearmanr(X[:, i, k], Rd[:, i])[0] for i in range(N)])
    print(f"f{k:02d}: mean={c.mean():+.4f} std across assets={c.std(ddof=1):.4f} (sampling std if homogeneous ~{1/np.sqrt(T):.4f}) min={c.min():+.4f} max={c.max():+.4f} share positive={np.mean(c > 0):.3f}")

print("\n== F MULTIVARIATE: per-day cross-sectional OLS of demeaned fwd return on within-day z-scored features (Fama-MacBeth), coefficient in bp per 1 sd, t-stat, by half ==")
Z = (X - X.mean(1, keepdims=True)) / X.std(1, keepdims=True)
B = np.array([np.linalg.lstsq(Z[t], Rd[t], rcond=None)[0] for t in range(T)])
for k in range(F):
    b = B[:, k]
    print(f"f{k:02d}: full {b.mean()*1e4:+6.2f} (t={b.mean()/b.std(ddof=1)*np.sqrt(T):+5.1f}); days 0-749 {b[:750].mean()*1e4:+6.2f} (t={b[:750].mean()/b[:750].std(ddof=1)*np.sqrt(750):+5.1f}); days 750-1499 {b[750:].mean()*1e4:+6.2f} (t={b[750:].mean()/b[750:].std(ddof=1)*np.sqrt(750):+5.1f})")
