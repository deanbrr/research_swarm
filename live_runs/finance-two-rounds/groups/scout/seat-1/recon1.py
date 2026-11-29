"""Data reconnaissance on the public dev split (train.npz). Usage: python recon1.py <train.npz>"""
import sys
import numpy as np
from scipy import stats

np.set_printoptions(linewidth=200, precision=4, suppress=True)
d = np.load(sys.argv[1], allow_pickle=False)
X = d["features"].astype(np.float64)
R = d["fwd_returns"].astype(np.float64)
T, N, F = X.shape

print("== 1 STRUCTURE ==")
for k in d.files:
    a = d[k]
    print(f"array {k}: shape={a.shape} dtype={a.dtype}")
print(f"day_index consecutive 0..{T-1}: {bool(np.array_equal(d['day_index'], np.arange(T)))}")
print(f"scored_from = {int(d['scored_from'])}")
print(f"NaN count features = {int(np.isnan(X).sum())} ; inf count features = {int(np.isinf(X).sum())}")
print(f"NaN count fwd_returns = {int(np.isnan(R).sum())} ; inf count fwd_returns = {int(np.isinf(R).sum())}")
print(f"exact zeros in fwd_returns = {int((R == 0).sum())} of {R.size}")
print(f"exact zeros in features = {int((X == 0).sum())} of {X.size}")
for k in range(F):
    v = X[:, :, k].ravel()
    print(f"feature f{k:02d}: n_unique={len(np.unique(v))} of {v.size} ; repeated-vs-previous-day share={np.mean(X[1:, :, k] == X[:-1, :, k]):.4f}")
dupdays = sum(1 for t in range(1, T) if np.array_equal(X[t], X[t - 1]))
print(f"days whose whole feature panel equals previous day = {dupdays}")
print(f"days whose return row equals previous day = {sum(1 for t in range(1, T) if np.array_equal(R[t], R[t-1]))}")

print("\n== 2 FEATURE MARGINALS (pooled over days and assets) ==")
print("feat      mean      std      min       p1      p50      p99      max     skew  exkurt")
for k in range(F):
    v = X[:, :, k].ravel()
    print(f"f{k:02d} {v.mean():9.4f} {v.std():8.4f} {v.min():8.3f} {np.percentile(v,1):8.3f} {np.percentile(v,50):8.3f} {np.percentile(v,99):8.3f} {v.max():8.3f} {stats.skew(v):8.3f} {stats.kurtosis(v):7.3f}")
print("\nper-day cross-sectional mean and std of each feature (averaged over days), and std over days of the cross-sectional mean")
print("feat  avg_xs_mean  avg_xs_std  std_of_xs_mean  share_of_var_between_assets")
for k in range(F):
    xm = X[:, :, k].mean(1)
    xs = X[:, :, k].std(1)
    am = X[:, :, k].mean(0)
    print(f"f{k:02d} {xm.mean():11.4f} {xs.mean():11.4f} {xm.std():14.4f} {am.var()/X[:, :, k].var():14.4f}")

print("\n== 3 RETURN MARGINALS ==")
v = R.ravel()
print(f"pooled returns: mean={v.mean():.6f} std={v.std():.6f} min={v.min():.5f} p0.1={np.percentile(v,0.1):.5f} p1={np.percentile(v,1):.5f} p50={np.percentile(v,50):.5f} p99={np.percentile(v,99):.5f} p99.9={np.percentile(v,99.9):.5f} max={v.max():.5f}")
print(f"pooled returns: skew={stats.skew(v):.3f} excess_kurtosis={stats.kurtosis(v):.3f}")
z = (v - v.mean()) / v.std()
print(f"share of |z|>3 = {np.mean(np.abs(z)>3):.5f} (normal 0.00270) ; share of |z|>5 = {np.mean(np.abs(z)>5):.6f} (normal 5.7e-07) ; max |z| = {np.abs(z).max():.2f}")
av = R.std(0)
print(f"per-asset daily vol: min={av.min():.5f} median={np.median(av):.5f} max={av.max():.5f} ratio max/min={av.max()/av.min():.2f}")
print("per-asset daily vol by asset: " + " ".join(f"{x:.4f}" for x in av))
am = R.mean(0)
print(f"per-asset mean daily return (bp): min={am.min()*1e4:.2f} median={np.median(am)*1e4:.2f} max={am.max()*1e4:.2f} ; t-stat range [{(am/(av/np.sqrt(T))).min():.2f}, {(am/(av/np.sqrt(T))).max():.2f}]")
mk = R.mean(1)
print(f"equal-weight market return: mean_bp={mk.mean()*1e4:.3f} daily_std={mk.std():.5f} annualised_sharpe={mk.mean()/mk.std()*np.sqrt(252):.3f}")
xs = R.std(1)
print(f"cross-sectional std of returns per day: mean={xs.mean():.5f} min={xs.min():.5f} max={xs.max():.5f}")

print("\n== 4 CROSS-SECTIONAL DEPENDENCE OF RETURNS ==")
C = np.corrcoef(R.T)
off = C[np.triu_indices(N, 1)]
print(f"pairwise return correlation: mean={off.mean():.4f} median={np.median(off):.4f} min={off.min():.4f} max={off.max():.4f}")
ev = np.linalg.eigvalsh(C)[::-1]
print("top 8 eigenvalue shares of return correlation matrix: " + " ".join(f"{x:.4f}" for x in ev[:8] / N))
Rd = R - R.mean(1, keepdims=True)
Cd = np.corrcoef(Rd.T)
evd = np.linalg.eigvalsh(Cd)[::-1]
print("top 8 eigenvalue shares after removing the daily cross-sectional mean: " + " ".join(f"{x:.4f}" for x in evd[:8] / N))
print(f"variance share of equal-weight market in pooled returns (R2 of r_i on market, avg over assets) = {np.mean([np.corrcoef(R[:, i], mk)[0,1]**2 for i in range(N)]):.4f}")

print("\n== 5 TIME DEPENDENCE OF RETURNS ==")
def acf(x, lag):
    x = x - x.mean()
    return float((x[lag:] * x[:-lag]).sum() / (x * x).sum())
band = 1.96 / np.sqrt(T)
print(f"95% band for a single series ACF = +/-{band:.4f}")
for lag in (1, 2, 3, 5, 10, 21):
    a_m = acf(mk, lag)
    a_i = np.mean([acf(R[:, i], lag) for i in range(N)])
    a_d = np.mean([acf(Rd[:, i], lag) for i in range(N)])
    a_abs = acf(np.abs(mk), lag)
    a_xs = acf(xs, lag)
    a_absi = np.mean([acf(np.abs(Rd[:, i]), lag) for i in range(N)])
    print(f"lag {lag:2d}: market_acf={a_m:+.4f} mean_asset_acf={a_i:+.4f} mean_demeaned_asset_acf={a_d:+.4f} abs_market_acf={a_abs:+.4f} xs_dispersion_acf={a_xs:+.4f} mean_abs_demeaned_asset_acf={a_absi:+.4f}")
print("cross-sectional (rank) autocorrelation of returns: mean over days of Spearman(r[t], r[t-lag]) with t-stat")
for lag in (1, 2, 3, 5, 10, 21):
    ic = np.array([stats.spearmanr(R[t], R[t - lag])[0] for t in range(lag, T)])
    print(f"lag {lag:2d}: mean_rank_corr={ic.mean():+.5f} t={ic.mean()/ic.std(ddof=1)*np.sqrt(len(ic)):+.2f}")

print("\n== 6 FEATURE PERSISTENCE ==")
print("feat  ts_acf1  ts_acf5  ts_acf21  xs_rank_acf1  xs_rank_acf5  xs_rank_acf21")
for k in range(F):
    a = [np.mean([acf(X[:, i, k], l) for i in range(N)]) for l in (1, 5, 21)]
    r = [np.mean([stats.spearmanr(X[t, :, k], X[t - l, :, k])[0] for t in range(l, T, 3)]) for l in (1, 5, 21)]
    print(f"f{k:02d} {a[0]:8.4f} {a[1]:8.4f} {a[2]:8.4f} {r[0]:13.4f} {r[1]:13.4f} {r[2]:14.4f}")

print("\n== 7 FEATURE-FEATURE CORRELATION (mean over days of cross-sectional Spearman) ==")
FC = np.zeros((F, F))
for t in range(0, T, 2):
    FC += stats.spearmanr(X[t])[0]
FC /= len(range(0, T, 2))
print("      " + " ".join(f"   f{k:02d}" for k in range(F)))
for k in range(F):
    print(f"f{k:02d}   " + " ".join(f"{FC[k, j]:+.3f}" for j in range(F)))
o = [(abs(FC[i, j]), i, j) for i in range(F) for j in range(i + 1, F)]
o.sort(reverse=True)
print("largest |corr| feature pairs: " + " ; ".join(f"f{i:02d}-f{j:02d} {FC[i, j]:+.3f}" for _, i, j in o[:6]))
