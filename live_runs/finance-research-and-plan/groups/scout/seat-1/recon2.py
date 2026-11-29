# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "scipy"]
# ///
"""Second pass: regimes inside features, conditional relations, snooping traps. Usage: recon2.py <train.npz> <outdir>"""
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
    a = a - a.mean(1, keepdims=True)
    b = b - b.mean(1, keepdims=True)
    den = np.sqrt((a * a).sum(1) * (b * b).sum(1))
    den[den == 0] = np.nan
    return (a * b).sum(1) / den


def ms(ic):
    ic = ic[np.isfinite(ic)]
    return ic.mean(), ic.mean() / ic.std(ddof=1) * np.sqrt(len(ic)), len(ic)


rkR = xs_rank(R)
rk = [xs_rank(X[:, :, k]) for k in range(F)]
IC = np.stack([xs_corr(rk[k], rkR) for k in range(F)], axis=1)   # [T, F]
Rd = R - R.mean(1, keepdims=True)
mkt = R.mean(1)
disp = R.std(1)

# ---------------------------------------------------------------- 5 f05 scale regime
o = Out("05_f05_scale_regime.txt")
o("f05: DAILY CROSS-SECTIONAL SCALE")
s5 = X[:, :, 5].std(1)
q = np.quantile(s5, [0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1])
o("quantiles of the daily cross-sectional std of f05 (min p10 p25 p50 p75 p90 p95 p99 max): " + " ".join(f"{v:.3f}" for v in q))
for thr in (1.5, 2, 3, 5):
    o(f"days with cross-sectional std of f05 above {thr}: {int((s5 > thr).sum())} of {T}")
o(f"autocorrelation of the daily std of f05: lag1 {acf(s5, 1):.4f} lag5 {acf(s5, 5):.4f} lag20 {acf(s5, 20):.4f}")
o(f"autocorrelation of log daily std of f05: lag1 {acf(np.log(s5), 1):.4f} lag5 {acf(np.log(s5), 5):.4f} lag20 {acf(np.log(s5), 20):.4f}")
a5 = np.abs(X[:, :, 5])
big = a5 > 6
o(f"cells with |f05| > 6: {int(big.sum())}; days containing at least one: {int(big.any(1).sum())}; assets containing at least one: {int(big.any(0).sum())}")
cnt = big.sum(1)
o(f"on days with at least one |f05| > 6 cell, number of such cells per day: mean {cnt[cnt > 0].mean():.2f} max {int(cnt.max())}")
pa = big.sum(0)
o(f"|f05| > 6 cells per asset: min {int(pa.min())} median {np.median(pa):.0f} max {int(pa.max())}")
# is the heavy tail a per-day scale (whole row scaled) or per-cell?
z5 = (X[:, :, 5] - X[:, :, 5].mean(1, keepdims=True)) / s5[:, None]
o(f"f05 standardised within each day: pooled excess kurtosis {stats.kurtosis(z5.ravel()):.3f} (raw pooled {stats.kurtosis(X[:, :, 5].ravel()):.3f}); max |z| {np.abs(z5).max():.2f}")
ps = X[:, :, 5].std(0)
z5a = (X[:, :, 5] - X[:, :, 5].mean(0)) / ps
o(f"f05 standardised within each asset: pooled excess kurtosis {stats.kurtosis(z5a.ravel()):.3f}")
o(f"correlation of daily std of f05 with: same-row dispersion of returns {np.corrcoef(s5, disp)[0, 1]:.4f}; same-row |market return| {np.corrcoef(s5, np.abs(mkt))[0, 1]:.4f}; "
  f"previous-row dispersion {np.corrcoef(s5[1:], disp[:-1])[0, 1]:.4f}; daily std of f08 {np.corrcoef(s5, X[:, :, 8].std(1))[0, 1]:.4f}; daily mean of f09 {np.corrcoef(s5, X[:, :, 9].mean(1))[0, 1]:.4f}")
o("")
o("f05: LABEL RELATION BY SCALE OF THE DAY (days sorted into quintiles of the daily cross-sectional std of f05)")
order = np.argsort(s5)
for qi in range(5):
    idx = order[qi * 300:(qi + 1) * 300]
    m, t, n = ms(IC[idx, 5])
    pic = xs_corr(X[idx][:, :, 5], R[idx])
    mp, tp, _ = ms(pic)
    # payoff of a unit-gross book proportional to demeaned f05
    w = X[idx][:, :, 5] - X[idx][:, :, 5].mean(1, keepdims=True)
    w = w / np.abs(w).sum(1, keepdims=True)
    pnl = (w * R[idx]).sum(1)
    o(f"scale quintile {qi + 1} (daily std {s5[idx].min():.2f} to {s5[idx].max():.2f}): rank IC mean {m:.4f} t {t:.2f} | pearson IC mean {mp:.4f} t {tp:.2f} | "
      f"mean same-row return of gross-1 book proportional to demeaned f05: {pnl.mean() * 1e4:.2f} bp")
o("")
o("f05: LABEL RELATION BY SIZE OF THE CELL (pooled; return is day-demeaned; f05 is day-demeaned)")
f5 = (X[:, :, 5] - X[:, :, 5].mean(1, keepdims=True)).ravel()
y = Rd.ravel()
edges = [0, 0.5, 1, 2, 4, 8, 100]
for lo, hi in zip(edges[:-1], edges[1:]):
    msk = (np.abs(f5) >= lo) & (np.abs(f5) < hi)
    sgn = np.sign(f5[msk]) * y[msk]
    o(f"|f05| in [{lo}, {hi}): cells {int(msk.sum())}; mean of sign(f05) x demeaned return {sgn.mean() * 1e4:.2f} bp (se {sgn.std() / np.sqrt(msk.sum()) * 1e4:.2f} bp); "
      f"mean |demeaned return| {np.abs(y[msk]).mean() * 1e4:.1f} bp")
o("")
o("f05 IN THE FIRST AND LAST DAYS OF THE FILE (daily cross-sectional std)")
o("days 0-19: " + " ".join(f"{v:.2f}" for v in s5[:20]))
o("days 1480-1499: " + " ".join(f"{v:.2f}" for v in s5[-20:]))
blk = [s5[b * 100:(b + 1) * 100] for b in range(15)]
o("mean daily std of f05 per 100-day block: " + " ".join(f"{b.mean():.2f}" for b in blk))
o("share of days with std above 2 per 100-day block: " + " ".join(f"{(b > 2).mean():.2f}" for b in blk))
o.close()

# ---------------------------------------------------------------- 6 f09 and conditional relations
o = Out("06_f09_and_conditioning.txt")
o("f09: THE COMMON COMPONENT")
m9 = X[:, :, 9].mean(1)
o(f"daily cross-sectional mean of f09: std {m9.std():.4f} min {m9.min():.4f} max {m9.max():.4f}; acf lag1 {acf(m9, 1):.4f} lag5 {acf(m9, 5):.4f} lag20 {acf(m9, 20):.4f} lag60 {acf(m9, 60):.4f} lag120 {acf(m9, 120):.4f}")
dm9 = np.diff(m9)
o(f"daily change of that mean: std {dm9.std():.4f} excess kurtosis {stats.kurtosis(dm9):.2f} max |change| {np.abs(dm9).max():.4f}; days with |change| > 1: {int((np.abs(dm9) > 1).sum())}")
o(f"share of days with positive daily mean of f09: {(m9 > 0).mean():.4f}; number of sign changes: {int((np.diff(np.sign(m9)) != 0).sum())}")
runs = np.diff(np.flatnonzero(np.concatenate(([True], np.diff(np.sign(m9)) != 0, [True]))))
o(f"runs of constant sign of the daily mean of f09: count {len(runs)} median length {np.median(runs):.0f} max length {int(runs.max())}")
res9 = X[:, :, 9] - m9[:, None]
o(f"f09 residual after removing the daily mean: pooled std {res9.std():.4f}; lag-1 time-series acf (mean over assets) {np.mean([acf(res9[:, i], 1) for i in range(N)]):.4f}")
o("correlation of the daily mean of f09 (known at the close) with same-row quantities (labels):")
o(f"market return {np.corrcoef(m9, mkt)[0, 1]:.4f} | |market return| {np.corrcoef(m9, np.abs(mkt))[0, 1]:.4f} | return dispersion {np.corrcoef(m9, disp)[0, 1]:.4f}")
for k in (1, 3, 5, 6):
    c = np.corrcoef(m9, IC[:, k])[0, 1]
    pos, neg = IC[m9 > 0, k], IC[m9 <= 0, k]
    mp, tp, n_p = ms(pos)
    mn, tn, n_n = ms(neg)
    dif = (mp - mn) / np.sqrt(pos.var(ddof=1) / n_p + neg.var(ddof=1) / n_n)
    o(f"daily rank IC of {names[k]} vs daily mean of f09: correlation {c:.4f} | IC on days with mean f09 > 0: {mp:.4f} (t {tp:.2f}, {n_p} days) | on days with mean f09 <= 0: {mn:.4f} (t {tn:.2f}, {n_n} days) | t of difference {dif:.2f}")
o(f"white-noise 95% band for a correlation over 1500 days: +/- {1.96 / np.sqrt(T):.4f}")
o("")
o("SCAN: correlation of the daily rank IC of feature k (rows) with the daily cross-sectional MEAN of feature j (columns)")
o("        " + " ".join(f"{n:>6}" for n in names))
MM = np.zeros((F, F))
for k in range(F):
    for j in range(F):
        MM[k, j] = np.corrcoef(IC[:, k], X[:, :, j].mean(1))[0, 1]
    o(f"IC {names[k]} " + " ".join(f"{MM[k, j]:6.3f}" for j in range(F)))
o(f"cells with |correlation| > 0.0506 (the 95% band): {int((np.abs(MM) > 1.96 / np.sqrt(T)).sum())} of {F * F} (about {0.05 * F * F:.1f} expected by chance); largest |correlation| {np.abs(MM).max():.4f} at IC {names[int(np.argmax(np.abs(MM)) // F)]} x mean {names[int(np.argmax(np.abs(MM)) % F)]}")
o("")
o("ROLLING STABILITY of the three features with a label relation: mean daily rank IC in 10 consecutive 150-day blocks")
for k in (1, 3, 5, 6):
    o(f"{names[k]}: " + " ".join(f"{IC[b * 150:(b + 1) * 150, k].mean():.4f}" for b in range(10)) + f" | block standard error about {0.1601 / np.sqrt(150):.4f}")
o("")
o("f03 IN THE LAST 300 DAYS: mean rank IC over days 1200-1499 by 100-day block, and of f03 at earlier dates against the same labels")
for b in range(12, 15):
    o(f"days {b * 100}-{b * 100 + 99}: f03 rank IC {IC[b * 100:(b + 1) * 100, 3].mean():.4f} f06 rank IC {IC[b * 100:(b + 1) * 100, 6].mean():.4f} f01 rank IC {IC[b * 100:(b + 1) * 100, 1].mean():.4f} f05 rank IC {IC[b * 100:(b + 1) * 100, 5].mean():.4f}")
ic3 = IC[:, 3]
first, last = ic3[:1200], ic3[1200:]
tdiff = (first.mean() - last.mean()) / np.sqrt(first.var(ddof=1) / len(first) + last.var(ddof=1) / len(last))
o(f"f03 rank IC days 0-1199: {first.mean():.4f}; days 1200-1499: {last.mean():.4f}; t of the difference {tdiff:.2f} (this block was picked after looking, 1 of 5 blocks)")
o("")
o("SHAPE OF THE LABEL RELATION: mean day-demeaned return (bp) by cross-sectional rank quintile of the feature (1 = lowest)")
for k in (1, 3, 5, 6, 8):
    qq = np.ceil(rk[k] / (N / 5)).astype(int)
    o(f"{names[k]}: " + " ".join(f"Q{g} {Rd[qq == g].mean() * 1e4:.2f}" for g in range(1, 6)) + f" | se per quintile about {Rd.std() / np.sqrt(T * N / 5) * 1e4:.2f} bp")
o("")
o("f03 AND f06 JOINTLY (correlation 0.705): daily rank IC of each after removing the other by a daily cross-sectional regression")
def resid(a, b):
    a = a - a.mean(1, keepdims=True)
    b = b - b.mean(1, keepdims=True)
    beta = (a * b).sum(1, keepdims=True) / (b * b).sum(1, keepdims=True)
    return a - beta * b
m, t, _ = ms(xs_corr(xs_rank(resid(X[:, :, 3], X[:, :, 6])), rkR))
o(f"f03 with f06 removed: mean rank IC {m:.4f} t {t:.2f}")
m, t, _ = ms(xs_corr(xs_rank(resid(X[:, :, 6], X[:, :, 3])), rkR))
o(f"f06 with f03 removed: mean rank IC {m:.4f} t {t:.2f}")
avg = (X[:, :, 3] - X[:, :, 3].mean(1, keepdims=True)) / X[:, :, 3].std(1, keepdims=True) + (X[:, :, 6] - X[:, :, 6].mean(1, keepdims=True)) / X[:, :, 6].std(1, keepdims=True)
m, t, _ = ms(xs_corr(xs_rank(avg), rkR))
o(f"equal-weight average of standardised f03 and f06: mean rank IC {m:.4f} t {t:.2f}")
for L in (1, 2, 3, 5):
    c = np.nanmean(xs_corr(X[L:, :, 3], X[:-L, :, 6]))
    c2 = np.nanmean(xs_corr(X[L:, :, 6], X[:-L, :, 3]))
    o(f"lead-lag at {L} days: corr(f03[t], f06[t-{L}]) {c:.4f} | corr(f06[t], f03[t-{L}]) {c2:.4f}")
o(f"same-day cross-sectional corr(f03, f06): {np.nanmean(xs_corr(X[:, :, 3], X[:, :, 6])):.4f}")
o("")
o("PAST RETURNS AFTER REMOVING f01: daily rank IC of the past-L-day return, residualised on f01 within each day, against the next return")
cs = np.cumsum(np.vstack([np.zeros((1, N)), R]), axis=0)
for L in (1, 2, 5, 10, 20):
    past = cs[L:T] - cs[0:T - L]
    m0, t0, _ = ms(xs_corr(xs_rank(past), rkR[L:]))
    m1, t1, _ = ms(xs_corr(xs_rank(resid(past, X[L:, :, 1])), rkR[L:]))
    both = resid(resid(resid(past, X[L:, :, 1]), X[L:, :, 3]), X[L:, :, 5])
    m2, t2, _ = ms(xs_corr(xs_rank(both), rkR[L:]))
    o(f"past {L}-day return: raw rank IC {m0:.4f} (t {t0:.2f}) | after removing f01 {m1:.4f} (t {t1:.2f}) | after removing f01, f03, f05 {m2:.4f} (t {t2:.2f})")
o.close()

# ---------------------------------------------------------------- 7 assets, snooping traps, misc
o = Out("07_assets_and_traps.txt")
o("PER-ASSET MEAN RETURN: does it persist? (a rule that learns asset means from the whole dev file sees its own labels)")
h = T // 2
m1, m2 = R[:h].mean(0), R[h:].mean(0)
o(f"correlation across the 40 assets of mean return in days 0-749 with mean return in days 750-1499: pearson {np.corrcoef(m1, m2)[0, 1]:.4f} spearman {stats.spearmanr(m1, m2)[0]:.4f}")
full = R.mean(0)
icf = xs_corr(np.tile(stats.rankdata(full), (T, 1)), rkR)
m, t, _ = ms(icf)
o(f"daily rank IC of the FULL-FILE per-asset mean return against the same file's returns (in-sample, circular): {m:.4f} t {t:.2f}")
ico = xs_corr(np.tile(stats.rankdata(m1), (T - h, 1)), rkR[h:])
m, t, _ = ms(ico)
o(f"daily rank IC of the per-asset mean return of days 0-749 against returns of days 750-1499 (out of sample): {m:.4f} t {t:.2f}")
thirds = [R[b * 500:(b + 1) * 500].mean(0) for b in range(3)]
o(f"spearman of per-asset mean return between thirds: 1 vs 2 {stats.spearmanr(thirds[0], thirds[1])[0]:.4f} | 2 vs 3 {stats.spearmanr(thirds[1], thirds[2])[0]:.4f} | 1 vs 3 {stats.spearmanr(thirds[0], thirds[2])[0]:.4f}")
# is asset mean return explained by asset mean of f01?
f1m = X[:, :, 1].mean(0)
o(f"correlation across assets of full-file mean return with full-file mean of f01: {np.corrcoef(full, f1m)[0, 1]:.4f}; with mean of f03: {np.corrcoef(full, X[:, :, 3].mean(0))[0, 1]:.4f}; with mean of f00: {np.corrcoef(full, X[:, :, 0].mean(0))[0, 1]:.4f}")
o("")
o("ASSET CHARACTERISTICS vs FEATURE FIXED EFFECTS (correlation across the 40 assets; 95% band about +/- 0.31)")
vol = R.std(0)
beta = np.array([np.cov(R[:, i], mkt)[0, 1] / mkt.var(ddof=1) for i in range(N)])
for k in range(F):
    fm = X[:, :, k].mean(0)
    fs = X[:, :, k].std(0)
    o(f"{names[k]}: asset mean of feature vs asset vol {np.corrcoef(fm, vol)[0, 1]:.3f} vs asset beta {np.corrcoef(fm, beta)[0, 1]:.3f} | asset std of feature vs asset vol {np.corrcoef(fs, vol)[0, 1]:.3f}")
o(f"correlation across assets of vol with beta: {np.corrcoef(vol, beta)[0, 1]:.4f}; of vol with mean return: {np.corrcoef(vol, full)[0, 1]:.4f}; of beta with mean return: {np.corrcoef(beta, full)[0, 1]:.4f}")
o("")
o("DO FEATURES PREDICT THE SIZE OF THE NEXT MOVE? daily rank IC of the feature, and of |feature - daily mean|, against |day-demeaned label|")
aR = xs_rank(np.abs(Rd))
for k in range(F):
    m, t, _ = ms(xs_corr(rk[k], aR))
    ab = np.abs(X[:, :, k] - X[:, :, k].mean(1, keepdims=True))
    m2, t2, _ = ms(xs_corr(xs_rank(ab), aR))
    o(f"{names[k]}: feature vs |label| rank IC {m:.4f} t {t:.2f} | |feature| vs |label| rank IC {m2:.4f} t {t2:.2f}")
volrank = np.tile(stats.rankdata(R[:h].std(0)), (T - h, 1))
m, t, _ = ms(xs_corr(volrank, aR[h:]))
o(f"for scale: per-asset vol of days 0-749 vs |label| on days 750-1499: rank IC {m:.4f} t {t:.2f}")
o("")
o("CROSS-ASSET LEAD-LAG: correlation of asset i's return on row t with asset j's return on row t+1 (1600 ordered pairs incl. own)")
A = (R[:-1] - R[:-1].mean(0)) / R[:-1].std(0)
B = (R[1:] - R[1:].mean(0)) / R[1:].std(0)
LL = A.T @ B / (T - 1)
o(f"lead-lag correlations: mean {LL.mean():.4f} std {LL.std():.4f} (pure noise std {1 / np.sqrt(T - 1):.4f}) max {LL.max():.4f} min {LL.min():.4f}; cells beyond 3 noise std: {int((np.abs(LL) > 3 / np.sqrt(T - 1)).sum())} of {LL.size} (about {LL.size * 2 * stats.norm.sf(3):.1f} expected)")
o("")
o("PERIODICITY: market return and f01 / f05 rank IC by day number modulo 5 and modulo 21 (F-test p-value of equal means)")
for per in (5, 21):
    for label, s in (("market return", mkt), ("f01 rank IC", IC[:, 1]), ("f05 rank IC", IC[:, 5]), ("dispersion", disp)):
        groups = [s[np.arange(T) % per == g] for g in range(per)]
        o(f"modulo {per}, {label}: one-way ANOVA p-value {stats.f_oneway(*groups)[1]:.4f}")
o("")
o("FEATURE-LABEL RELATION PER ASSET: time-series rank correlation of the feature with the label, per asset")
for k in (1, 3, 5):
    c = np.array([stats.spearmanr(X[:, i, k], R[:, i])[0] for i in range(N)])
    o(f"{names[k]}: per-asset time-series spearman with label: mean {c.mean():.4f} std across assets {c.std(ddof=1):.4f} (noise std {1 / np.sqrt(T):.4f}) min {c.min():.4f} max {c.max():.4f}; assets with positive sign {int((c > 0).sum())} of {N}")
o("")
o("CROSS-SECTIONAL vs TIME-SERIES: does the daily MEAN of a feature predict the market return? (t of the slope, 1500 days)")
for k in (1, 3, 5, 9):
    fm = X[:, :, k].mean(1)
    r = np.corrcoef(fm, mkt)[0, 1]
    o(f"{names[k]}: correlation of daily mean with market label {r:.4f} (t {r * np.sqrt(T - 2) / np.sqrt(1 - r * r):.2f})")
o("note: the evaluator subtracts the mean weight, so a market-direction forecast earns nothing by construction")
o.close()
print("done")
