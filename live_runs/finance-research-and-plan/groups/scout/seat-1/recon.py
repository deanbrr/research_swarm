# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "scipy"]
# ///
"""Data reconnaissance of the public dev split (train.npz). Usage: recon.py <train.npz> <outdir>"""
import sys
import numpy as np
from scipy import stats

src, outdir = sys.argv[1], sys.argv[2]
d = np.load(src, allow_pickle=False)
X = d["features"].astype(np.float64)
R = d["fwd_returns"].astype(np.float64)
T, N, F = X.shape
names = [str(s) for s in d["feature_names"]]


class Out:
    def __init__(self, name):
        self.f = open(f"{outdir}/{name}", "w", encoding="utf-8", newline="\n")

    def __call__(self, s=""):
        self.f.write(s + "\n")

    def close(self):
        self.f.close()


def acf(x, lag):
    x = x - x.mean()
    return float((x[lag:] * x[:-lag]).sum() / (x * x).sum())


def xs_rank(a):
    return stats.rankdata(a, axis=1)


def xs_corr(a, b):
    """per-day cross-sectional Pearson correlation between rows of a and b"""
    a = a - a.mean(1, keepdims=True)
    b = b - b.mean(1, keepdims=True)
    den = np.sqrt((a * a).sum(1) * (b * b).sum(1))
    den[den == 0] = np.nan
    return (a * b).sum(1) / den


def ic_stats(ic):
    ic = ic[np.isfinite(ic)]
    m, s = ic.mean(), ic.std(ddof=1)
    return m, s, m / s * np.sqrt(len(ic)), len(ic)


# ---------------------------------------------------------------- 1 structure
o = Out("01_structure.txt")
o("STRUCTURE AND INTEGRITY OF train.npz")
for k in d.files:
    a = d[k]
    o(f"array {k}: shape {a.shape} dtype {a.dtype}")
o(f"scored_from = {int(d['scored_from'])}")
di = d["day_index"]
o(f"day_index first {int(di[0])} last {int(di[-1])} all consecutive: {bool((np.diff(di) == 1).all())}")
o(f"features: NaN count {int(np.isnan(X).sum())} inf count {int(np.isinf(X).sum())}")
o(f"fwd_returns: NaN count {int(np.isnan(R).sum())} inf count {int(np.isinf(R).sum())}")
o(f"fwd_returns exact zeros: {int((R == 0).sum())} of {R.size}")
o(f"features exact zeros: {int((X == 0).sum())} of {X.size}")
o(f"fwd_returns min {R.min():.6f} max {R.max():.6f}; values <= -1: {int((R <= -1).sum())}")
# duplicates
dup_days = sum(int(np.array_equal(X[t], X[t - 1])) for t in range(1, T))
o(f"days whose whole feature panel equals the previous day: {dup_days}")
dup_r = sum(int(np.array_equal(R[t], R[t - 1])) for t in range(1, T))
o(f"days whose whole return row equals the previous day: {dup_r}")
for k in range(F):
    same = int((X[1:, :, k] == X[:-1, :, k]).sum())
    uniq = len(np.unique(X[:, :, k]))
    o(f"feature {names[k]}: unchanged-from-yesterday cells {same} of {(T - 1) * N}; distinct values {uniq} of {T * N}")
same_r = int((R[1:] == R[:-1]).sum())
o(f"fwd_returns: unchanged-from-yesterday cells {same_r} of {(T - 1) * N}; distinct values {len(np.unique(R))} of {T * N}")
# identical asset columns
mx = 0.0
C = np.corrcoef(R.T)
iu = np.triu_indices(N, 1)
o(f"max pairwise return correlation between two assets: {C[iu].max():.4f}; min {C[iu].min():.4f}")
# outliers
o("")
o("OUTLIERS (robust z = (x - median) / (1.4826 * MAD), pooled over all cells of the array)")
for label, a in [("fwd_returns", R)] + [(names[k], X[:, :, k]) for k in range(F)]:
    med = np.median(a)
    mad = 1.4826 * np.median(np.abs(a - med))
    z = np.abs(a - med) / mad
    o(f"{label}: cells with robust |z| > 6: {int((z > 6).sum())}; > 10: {int((z > 10).sum())}; max robust |z| {z.max():.2f}")
o.close()

# ---------------------------------------------------------------- 2 feature distributions
o = Out("02_feature_distributions.txt")
o("FEATURE DISTRIBUTIONS (pooled over 1500 days x 40 assets)")
o("columns: mean, std, skew, excess kurtosis, min, 1%, 50%, 99%, max")
for k in range(F):
    a = X[:, :, k].ravel()
    q = np.quantile(a, [0, 0.01, 0.5, 0.99, 1])
    o(f"{names[k]}: mean {a.mean():.4f} std {a.std():.4f} skew {stats.skew(a):.3f} exkurt {stats.kurtosis(a):.3f} "
      f"min {q[0]:.4f} p01 {q[1]:.4f} p50 {q[2]:.4f} p99 {q[3]:.4f} max {q[4]:.4f}")
o("")
o("VARIANCE DECOMPOSITION of each feature: share of pooled variance that is (a) the daily cross-sectional mean")
o("(common time factor), (b) the per-asset time mean (asset fixed effect), (c) the rest")
for k in range(F):
    a = X[:, :, k]
    tot = a.var()
    day = a.mean(1).var()
    ast = a.mean(0).var()
    o(f"{names[k]}: common-day share {day / tot:.4f} asset-fixed-effect share {ast / tot:.4f} residual share {1 - day / tot - ast / tot:.4f}")
o("")
o("PERSISTENCE of each feature: autocorrelation of the per-asset time series (mean over 40 assets) at lags 1, 5, 20,")
o("and mean day-over-day cross-sectional Spearman rank correlation at lags 1, 5, 20")
rk = [xs_rank(X[:, :, k]) for k in range(F)]
for k in range(F):
    a = X[:, :, k]
    ac = [np.mean([acf(a[:, i], L) for i in range(N)]) for L in (1, 5, 20)]
    rc = [np.nanmean(xs_corr(rk[k][L:], rk[k][:-L])) for L in (1, 5, 20)]
    o(f"{names[k]}: ts-acf lag1 {ac[0]:.4f} lag5 {ac[1]:.4f} lag20 {ac[2]:.4f} | rank-autocorr lag1 {rc[0]:.4f} lag5 {rc[1]:.4f} lag20 {rc[2]:.4f}")
o("")
o("RANK-BOOK TURNOVER implied by each feature alone: weights = (rank - mean rank) scaled to gross 1,")
o("mean over days of sum|w_t - w_{t-1}| (the hard limit is 0.5)")
for k in range(F):
    w = rk[k] - rk[k].mean(1, keepdims=True)
    w = w / np.abs(w).sum(1, keepdims=True)
    to = np.abs(np.diff(w, axis=0)).sum(1).mean()
    o(f"{names[k]}: mean daily turnover of rank book {to:.4f}")
o("")
o("CROSS-FEATURE CORRELATION (pooled Pearson, after removing each day's cross-sectional mean)")
Xd = X - X.mean(1, keepdims=True)
flat = Xd.reshape(T * N, F)
CF = np.corrcoef(flat.T)
o("      " + " ".join(f"{n:>6}" for n in names))
for k in range(F):
    o(f"{names[k]:>5} " + " ".join(f"{CF[k, j]:6.3f}" for j in range(F)))
pairs = sorted(((abs(CF[i, j]), i, j) for i in range(F) for j in range(i + 1, F)), reverse=True)
o("largest absolute cross-feature correlations:")
for v, i, j in pairs[:8]:
    o(f"pair {names[i]} {names[j]}: correlation {CF[i, j]:.4f}")
ev = np.linalg.eigvalsh(CF)[::-1]
o("eigenvalues of the feature correlation matrix: " + " ".join(f"{e:.3f}" for e in ev))
o("")
o("DRIFT of each feature across five consecutive 300-day blocks: block mean / block std of the pooled values")
for k in range(F):
    a = X[:, :, k]
    parts = [a[b * 300:(b + 1) * 300] for b in range(5)]
    o(f"{names[k]}: block means " + " ".join(f"{p.mean():.4f}" for p in parts) + " | block stds " + " ".join(f"{p.std():.4f}" for p in parts))
o.close()

# ---------------------------------------------------------------- 3 returns
o = Out("03_returns.txt")
o("RETURN DISTRIBUTION (fwd_returns, 1500 days x 40 assets)")
a = R.ravel()
q = np.quantile(a, [0.001, 0.01, 0.5, 0.99, 0.999])
o(f"pooled: mean {a.mean() * 1e4:.3f} bp std {a.std() * 1e4:.2f} bp skew {stats.skew(a):.3f} exkurt {stats.kurtosis(a):.3f}")
o(f"pooled quantiles in bp: p0.1 {q[0] * 1e4:.1f} p1 {q[1] * 1e4:.1f} p50 {q[2] * 1e4:.2f} p99 {q[3] * 1e4:.1f} p99.9 {q[4] * 1e4:.1f}")
vol = R.std(0)
mu = R.mean(0)
o(f"per-asset daily vol in bp: min {vol.min() * 1e4:.1f} median {np.median(vol) * 1e4:.1f} max {vol.max() * 1e4:.1f} (ratio max/min {vol.max() / vol.min():.2f})")
o(f"per-asset mean daily return in bp: min {mu.min() * 1e4:.2f} median {np.median(mu) * 1e4:.2f} max {mu.max() * 1e4:.2f}")
tm = mu / (vol / np.sqrt(T))
o(f"per-asset t-stat of mean return: min {tm.min():.2f} max {tm.max():.2f}; assets with |t| > 2: {int((np.abs(tm) > 2).sum())} of {N}")
ek = stats.kurtosis(R, axis=0)
o(f"per-asset excess kurtosis: min {ek.min():.2f} median {np.median(ek):.2f} max {ek.max():.2f}")
z = (R - R.mean(0)) / R.std(0)
o(f"cells beyond 4 per-asset standard deviations: {int((np.abs(z) > 4).sum())} of {R.size} (a normal would give {R.size * 2 * stats.norm.sf(4):.1f})")
o("")
o("CROSS-SECTIONAL DEPENDENCE")
mkt = R.mean(1)
o(f"equal-weight market return: mean {mkt.mean() * 1e4:.3f} bp std {mkt.std() * 1e4:.2f} bp annualised vol {mkt.std() * np.sqrt(252):.4f}")
o(f"mean pairwise return correlation between assets: {C[iu].mean():.4f} (median {np.median(C[iu]):.4f})")
evr = np.linalg.eigvalsh(np.corrcoef(R.T))[::-1]
o("top 6 eigenvalue shares of the 40x40 return correlation matrix: " + " ".join(f"{e / N:.4f}" for e in evr[:6]))
mp = (1 + np.sqrt(N / T)) ** 2
o(f"Marchenko-Pastur upper edge for pure noise at N/T={N / T:.4f}: eigenvalue {mp:.4f}; eigenvalues above it: {int((evr > mp).sum())}")
Rd = R - R.mean(1, keepdims=True)
Cd = np.corrcoef(Rd.T)
evd = np.linalg.eigvalsh(Cd)[::-1]
o(f"after removing the daily cross-sectional mean: mean pairwise correlation {Cd[iu].mean():.4f}; top 6 eigenvalues " + " ".join(f"{e:.3f}" for e in evd[:6]))
beta = np.array([np.cov(R[:, i], mkt)[0, 1] / mkt.var(ddof=1) for i in range(N)])
o(f"beta of each asset to the equal-weight market: min {beta.min():.3f} median {np.median(beta):.3f} max {beta.max():.3f}")
disp = R.std(1)
o(f"daily cross-sectional dispersion (std across assets) in bp: mean {disp.mean() * 1e4:.1f} min {disp.min() * 1e4:.1f} max {disp.max() * 1e4:.1f}")
o("")
o("DEPENDENCE OVER TIME")
for L in (1, 2, 3, 5, 10, 20):
    aa = np.array([acf(R[:, i], L) for i in range(N)])
    o(f"lag {L}: mean per-asset return autocorrelation {aa.mean():.4f} (se of the mean if independent {1 / np.sqrt(T * N):.4f}); market autocorrelation {acf(mkt, L):.4f}; "
      f"demeaned-return autocorrelation {np.mean([acf(Rd[:, i], L) for i in range(N)]):.4f}")
o(f"white-noise 95% band for one series of 1500 days: +/- {1.96 / np.sqrt(T):.4f}")
for L in (1, 5, 20):
    o(f"lag {L}: autocorrelation of |market return| {acf(np.abs(mkt), L):.4f}; of cross-sectional dispersion {acf(disp, L):.4f}; "
      f"mean per-asset autocorrelation of squared return {np.mean([acf(R[:, i] ** 2, L) for i in range(N)]):.4f}")
o("")
o("CROSS-SECTIONAL PREDICTABILITY OF RETURNS FROM PAST RETURNS (daily rank IC of the sum of the previous L returns")
o("against the next return; t = mean / std * sqrt(days))")
rkR = xs_rank(R)
cs = np.cumsum(np.vstack([np.zeros((1, N)), R]), axis=0)
for L in (1, 2, 5, 10, 20, 60, 120, 250):
    past = cs[L:T] - cs[0:T - L]          # sum of R[t-L .. t-1], known at close of day t
    ic = xs_corr(xs_rank(past), rkR[L:])
    m, s, t, n = ic_stats(ic)
    o(f"past {L}-day return vs next return: mean rank IC {m:.5f} std {s:.4f} t {t:.2f} days {n}")
o("")
o("REGIMES: five consecutive 300-day blocks")
for b in range(5):
    sl = slice(b * 300, (b + 1) * 300)
    Cb = np.corrcoef(R[sl].T)
    o(f"days {b * 300}-{(b + 1) * 300 - 1}: market mean {mkt[sl].mean() * 1e4:.2f} bp market vol {mkt[sl].std() * 1e4:.1f} bp "
      f"mean asset vol {R[sl].std(0).mean() * 1e4:.1f} bp dispersion {disp[sl].mean() * 1e4:.1f} bp mean pairwise corr {Cb[iu].mean():.4f}")
rv = np.array([mkt[i:i + 60].std() for i in range(0, T - 60 + 1, 20)])
o(f"rolling 60-day market vol in bp: min {rv.min() * 1e4:.1f} median {np.median(rv) * 1e4:.1f} max {rv.max() * 1e4:.1f} (ratio max/min {rv.max() / rv.min():.2f})")
rd = np.array([disp[i:i + 60].mean() for i in range(0, T - 60 + 1, 20)])
o(f"rolling 60-day mean dispersion in bp: min {rd.min() * 1e4:.1f} median {np.median(rd) * 1e4:.1f} max {rd.max() * 1e4:.1f} (ratio max/min {rd.max() / rd.min():.2f})")
vb = np.array([R[b * 300:(b + 1) * 300].std(0) for b in range(5)])
o(f"rank correlation of per-asset vol between first and last 300-day block: {stats.spearmanr(vb[0], vb[4])[0]:.4f}")
o.close()

# ---------------------------------------------------------------- 4 feature / return timing (leakage map)
o = Out("04_timing_and_leakage.txt")
o("TIMING MAP: mean daily cross-sectional rank correlation between features[t] and fwd_returns[t + s]")
o("s = 0 is the label (the tradable relation). s = -1 is the return realised on day t (legitimately known at the close of t).")
o("s = +1 is one day beyond the label. Cells are mean rank IC; t-stats in the second table.")
shifts = [-20, -10, -5, -3, -2, -1, 0, 1, 2, 3, 5, 10, 20]
M = np.zeros((F, len(shifts)))
TS = np.zeros((F, len(shifts)))
for k in range(F):
    for j, s in enumerate(shifts):
        if s >= 0:
            a, b = rk[k][:T - s], rkR[s:]
        else:
            a, b = rk[k][-s:], rkR[:T + s]
        m, sd, t, n = ic_stats(xs_corr(a, b))
        M[k, j], TS[k, j] = m, t
o("mean rank IC")
o("shift  " + " ".join(f"{s:>7d}" for s in shifts))
for k in range(F):
    o(f"{names[k]:>5}  " + " ".join(f"{M[k, j]:7.4f}" for j in range(len(shifts))))
o("t-statistics")
o("shift  " + " ".join(f"{s:>7d}" for s in shifts))
for k in range(F):
    o(f"{names[k]:>5}  " + " ".join(f"{TS[k, j]:7.2f}" for j in range(len(shifts))))
o("")
o("LABEL RELATION per feature (shift 0): Spearman and Pearson daily IC, t-stat, and mean IC in each 300-day block")
for k in range(F):
    ic = xs_corr(rk[k], rkR)
    m, sd, t, n = ic_stats(ic)
    icp = xs_corr(X[:, :, k], R)
    mp_, sdp, tp, _ = ic_stats(icp)
    blocks = " ".join(f"{np.nanmean(ic[b * 300:(b + 1) * 300]):.4f}" for b in range(5))
    o(f"{names[k]}: rank IC mean {m:.5f} std {sd:.4f} t {t:.2f} | pearson IC mean {mp_:.5f} t {tp:.2f} | block means {blocks} | IC lag-1 autocorr {acf(ic[np.isfinite(ic)], 1):.4f}")
o(f"under no relation the daily rank IC has std about {1 / np.sqrt(N - 1):.4f}, so its mean over 1500 days has standard error about {1 / np.sqrt((N - 1) * T):.5f}")
o("")
o("MAXIMUM POSSIBLE CONTEMPORANEOUS FIT: R^2 of fwd_returns[t] regressed on the 12 features[t] (pooled OLS, day-demeaned)")
Yd = Rd.reshape(-1)
A = flat
coef, *_ = np.linalg.lstsq(A, Yd, rcond=None)
r2 = 1 - ((Yd - A @ coef) ** 2).sum() / (Yd ** 2).sum()
o(f"pooled in-sample R^2 of label on all 12 features (day-demeaned): {r2:.6f}")
half = (T // 2) * N
c1, *_ = np.linalg.lstsq(A[:half], Yd[:half], rcond=None)
r2o = 1 - ((Yd[half:] - A[half:] @ c1) ** 2).sum() / (Yd[half:] ** 2).sum()
o(f"fit on days 0-749, R^2 on days 750-1499: {r2o:.6f}")
c2, *_ = np.linalg.lstsq(A[half:], Yd[half:], rcond=None)
o(f"correlation between the 12 coefficients fitted on the first and on the second half: {np.corrcoef(c1, c2)[0, 1]:.4f}")
sdx = A.std(0)
o("standardised coefficient (bp of return per 1 cross-sectional std of the feature), first half | second half | full:")
for k in range(F):
    o(f"{names[k]}: {c1[k] * sdx[k] * 1e4:.3f} | {c2[k] * sdx[k] * 1e4:.3f} | {coef[k] * sdx[k] * 1e4:.3f}")
o("")
o("IS ANY FEATURE BUILT FROM PAST RETURNS? R^2 of features[t] (day-demeaned) on the 20 previous realised returns")
o("fwd_returns[t-1] ... fwd_returns[t-20] (day-demeaned), pooled; and R^2 on the label and the two returns after it")
L = 20
past = np.stack([Rd[L - l:T - l] for l in range(1, L + 1)], axis=2).reshape(-1, L)
for k in range(F):
    y = Xd[L:, :, k].reshape(-1)
    c, *_ = np.linalg.lstsq(past, y, rcond=None)
    r2p = 1 - ((y - past @ c) ** 2).sum() / (y ** 2).sum()
    fut = np.stack([Rd[l:T - 2 + l] for l in range(0, 3)], axis=2).reshape(-1, 3)
    y2 = Xd[:T - 2, :, k].reshape(-1)
    cf, *_ = np.linalg.lstsq(fut, y2, rcond=None)
    r2f = 1 - ((y2 - fut @ cf) ** 2).sum() / (y2 ** 2).sum()
    big = int(np.argmax(np.abs(c))) + 1
    o(f"{names[k]}: R^2 on 20 past returns {r2p:.5f} (largest coefficient at lag {big}) | R^2 on label and next two returns {r2f:.5f}")
o(f"R^2 expected from pure noise: about {L / past.shape[0]:.5f} for the 20 past returns and {3 / (N * (T - 2)):.5f} for the 3 future ones")
o("")
o("DOES A FEATURE'S COMMON (DAILY MEAN) COMPONENT RELATE TO THE MARKET RETURN? correlation of the daily cross-sectional")
o("mean of each feature with the equal-weight market return of the same row (label) and of the previous row (known)")
for k in range(F):
    fm = X[:, :, k].mean(1)
    o(f"{names[k]}: corr with market label {np.corrcoef(fm, mkt)[0, 1]:.4f} | with market return realised that day {np.corrcoef(fm[1:], mkt[:-1])[0, 1]:.4f} | lag-1 acf of the daily mean {acf(fm, 1):.4f}")
o(f"white-noise 95% band: +/- {1.96 / np.sqrt(T):.4f}")
o("")
o("FULL-SAMPLE NORMALISATION CHECK: is any feature already standardised with statistics of the whole file?")
for k in range(F):
    a = X[:, :, k]
    dm = a.mean(1)
    ds = a.std(1)
    o(f"{names[k]}: daily cross-sectional mean ranges {dm.min():.4f} to {dm.max():.4f}; daily cross-sectional std ranges {ds.min():.4f} to {ds.max():.4f}; "
      f"pooled mean {a.mean():.5f} pooled std {a.std():.5f}; per-asset time mean ranges {a.mean(0).min():.4f} to {a.mean(0).max():.4f}; per-asset time std ranges {a.std(0).min():.4f} to {a.std(0).max():.4f}")
o("")
o("EDGE EFFECTS: first and last days of the file (pooled feature std in the first 20 days, days 20-1479, last 20 days)")
for k in range(F):
    a = X[:, :, k]
    o(f"{names[k]}: std first 20 days {a[:20].std():.4f} middle {a[20:-20].std():.4f} last 20 days {a[-20:].std():.4f}")
o(f"fwd_returns: std first 20 days {R[:20].std() * 1e4:.1f} bp middle {R[20:-20].std() * 1e4:.1f} bp last 20 days {R[-20:].std() * 1e4:.1f} bp")
o.close()
print("done")
