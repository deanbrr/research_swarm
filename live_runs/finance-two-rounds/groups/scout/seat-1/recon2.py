"""Recon part 2: lead/lag structure, leakage checks, regimes, outliers. Usage: python recon2.py <train.npz>
All numbers are descriptive statistics of the public dev data computed by this script; none is an evaluator score."""
import sys
import numpy as np
from scipy import stats

d = np.load(sys.argv[1], allow_pickle=False)
X = d["features"].astype(np.float64)
R = d["fwd_returns"].astype(np.float64)
T, N, F = X.shape


def rank_rows(a):
    return stats.rankdata(a, axis=1)


def daily_ic(a, b):
    """per-day cross-sectional Spearman between rows of a and rows of b"""
    ra, rb = rank_rows(a), rank_rows(b)
    ra -= ra.mean(1, keepdims=True)
    rb -= rb.mean(1, keepdims=True)
    return (ra * rb).sum(1) / np.sqrt((ra * ra).sum(1) * (rb * rb).sum(1))


def ms(ic):
    return ic.mean(), ic.mean() / ic.std(ddof=1) * np.sqrt(len(ic))


print("== A STORAGE PRECISION ==")
print(f"features identical after float16 round trip: {bool(np.array_equal(d['features'], d['features'].astype(np.float16).astype(np.float32)))}")
print(f"fwd_returns identical after float16 round trip: {bool(np.array_equal(d['fwd_returns'], d['fwd_returns'].astype(np.float16).astype(np.float32)))}")
print(f"n_unique fwd_returns = {len(np.unique(R))} of {R.size}")

print("\n== B LEAD/LAG: mean daily cross-sectional Spearman of features[t] with returns at offset h ==")
print("offset h: fwd_returns[t+h]. h=0 is the tradable label; h=-1 is the return realised on day t (known); h>=1 is beyond the label")
hs = (-5, -3, -2, -1, 0, 1, 2, 5, 10)
print("feat " + " ".join(f"   h={h:+3d}(t)    " for h in hs))
for k in range(F):
    out = []
    for h in hs:
        if h >= 0:
            a, b = X[: T - h, :, k], R[h:]
        else:
            a, b = X[-h:, :, k], R[: T + h]
        m, t = ms(daily_ic(a, b))
        out.append(f"{m:+.4f}({t:+6.1f})")
    print(f"f{k:02d}  " + " ".join(out))

print("\n== C LABEL IC (h=0) BY SUB-PERIOD: mean daily Spearman(features[t], fwd_returns[t]) ==")
blocks = [(0, 500), (500, 1000), (1000, 1500)]
six = [(i * 250, (i + 1) * 250) for i in range(6)]
print("feat    full(t)        days0-499(t)   days500-999(t) days1000-1499(t) | six 250-day blocks (mean IC)")
ICs = {}
for k in range(F):
    ic = daily_ic(X[:, :, k], R)
    ICs[k] = ic
    m, t = ms(ic)
    parts = " ".join("{:+.4f}({:+5.1f})".format(*ms(ic[a:b])) for a, b in blocks)
    sx = " ".join(f"{ic[a:b].mean():+.4f}" for a, b in six)
    print(f"f{k:02d} {m:+.4f}({t:+5.1f}) {parts} | {sx}")
print(f"standard error of a mean daily IC over 1500 days ~ {1/np.sqrt(N-1)/np.sqrt(T):.4f}; over 500 days ~ {1/np.sqrt(N-1)/np.sqrt(500):.4f}; over 250 days ~ {1/np.sqrt(N-1)/np.sqrt(250):.4f}")

print("\n== D LABEL IC OF EACH FEATURE CONDITIONAL ON THE SIGN OF THE DAY'S CROSS-SECTIONAL MEAN OF f09 ==")
m9 = X[:, :, 9].mean(1)
print(f"f09 cross-sectional mean series: mean={m9.mean():+.4f} std={m9.std():.4f} min={m9.min():+.3f} max={m9.max():+.3f} acf1={np.corrcoef(m9[1:], m9[:-1])[0,1]:.4f} acf5={np.corrcoef(m9[5:], m9[:-5])[0,1]:.4f} acf21={np.corrcoef(m9[21:], m9[:-21])[0,1]:.4f} acf63={np.corrcoef(m9[63:], m9[:-63])[0,1]:.4f}")
print(f"share of days with f09 xs-mean > 0: {np.mean(m9 > 0):.4f}; number of sign changes: {int((np.sign(m9[1:]) != np.sign(m9[:-1])).sum())}; mean run length (days): {T / (1 + (np.sign(m9[1:]) != np.sign(m9[:-1])).sum()):.1f}")
print("share of days with f09 xs-mean > 0 in six 250-day blocks: " + " ".join(f"{np.mean(m9[a:b] > 0):.3f}" for a, b in six))
print(f"within-day demeaned f09: pooled std={np.std(X[:, :, 9] - m9[:, None]):.4f}")
mk = R.mean(1)
print(f"corr(f09 xs-mean[t], market fwd return[t]) = {np.corrcoef(m9, mk)[0,1]:+.4f}; corr with market return realised on t (fwd[t-1]) = {np.corrcoef(m9[1:], mk[:-1])[0,1]:+.4f}; corr(f09 xs-mean[t], |market fwd return[t]|) = {np.corrcoef(m9, np.abs(mk))[0,1]:+.4f}; corr(f09 xs-mean[t], xs dispersion of fwd returns[t]) = {np.corrcoef(m9, R.std(1))[0,1]:+.4f}")
pos, neg = m9 > 0, m9 <= 0
print(f"days f09mean>0: {int(pos.sum())}; days f09mean<=0: {int(neg.sum())}")
print("feat   IC|f09mean>0 (t)   IC|f09mean<=0 (t)   difference_t")
for k in range(F):
    ic = ICs[k]
    a, b = ic[pos], ic[neg]
    dt = (a.mean() - b.mean()) / np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    print(f"f{k:02d}   {a.mean():+.4f}({ms(a)[1]:+5.1f})   {b.mean():+.4f}({ms(b)[1]:+5.1f})   {dt:+.2f}")
print("same split for terciles of f09 xs-mean (low / mid / high), mean IC:")
q1, q2 = np.percentile(m9, [33.333, 66.667])
for k in range(F):
    ic = ICs[k]
    print(f"f{k:02d}   low {ic[m9 <= q1].mean():+.4f}   mid {ic[(m9 > q1) & (m9 <= q2)].mean():+.4f}   high {ic[m9 > q2].mean():+.4f}")

print("\n== E MONOTONICITY: mean next-day return (bp, cross-sectionally demeaned) by within-day quintile of each feature ==")
Rd = R - R.mean(1, keepdims=True)
for k in range(F):
    q = np.floor((rank_rows(X[:, :, k]) - 1) / (N / 5)).astype(int)
    print(f"f{k:02d}  " + " ".join(f"Q{j+1} {Rd[q == j].mean()*1e4:+6.2f}" for j in range(5)))

print("\n== F OUTLIERS IN f05 AND f08 ==")
for k in (5, 8):
    v = X[:, :, k]
    med = np.median(v)
    mad = np.median(np.abs(v - med)) * 1.4826
    print(f"f{k:02d}: robust scale (MAD*1.4826)={mad:.4f} vs std={v.std():.4f}")
    for th in (4, 6, 10):
        m = np.abs(v - med) > th * mad
        print(f"f{k:02d}: share beyond {th} robust sd = {m.mean():.5f} (count {int(m.sum())}); days containing one = {int(m.any(1).sum())}; assets containing one = {int(m.any(0).sum())}; max count on one day = {int(m.sum(1).max())}; max count for one asset = {int(m.sum(0).max())}")
    m = np.abs(v - med) > 4 * mad
    cnt = [int(m[a:b].sum()) for a, b in six]
    print(f"f{k:02d}: count beyond 4 robust sd per 250-day block: {cnt}")
    if m.sum() > 5:
        nxt = np.zeros_like(m)
        nxt[1:] = m[:-1]
        print(f"f{k:02d}: P(outlier at t+1 | outlier at t, same asset) = {(m[1:] & m[:-1]).sum() / max(1, m[:-1].sum()):.4f}")
        print(f"f{k:02d}: mean |demeaned fwd return| on outlier cells = {np.abs(Rd[m]).mean():.5f}; on other cells = {np.abs(Rd[~m]).mean():.5f}")
        print(f"f{k:02d}: mean sign(feature)*demeaned fwd return on outlier cells (bp) = {(np.sign(v[m]) * Rd[m]).mean()*1e4:+.2f} +/- {Rd[m].std()/np.sqrt(m.sum())*1e4:.2f}")
        print(f"f{k:02d}: Pearson pooled corr with demeaned fwd return = {np.corrcoef(v.ravel(), Rd.ravel())[0,1]:+.5f}; Spearman = {stats.spearmanr(v.ravel(), Rd.ravel())[0]:+.5f}; Pearson on non-outlier cells = {np.corrcoef(v[~m], Rd[~m])[0,1]:+.5f}")
    core = v[np.abs(v - med) <= 4 * mad]
    print(f"f{k:02d}: excess kurtosis of the non-outlier core = {stats.kurtosis(core):.3f}; std of core = {core.std():.4f}; std of outliers = {v[m].std():.4f}")

print("\n== G REGIMES IN RETURNS: six 250-day blocks ==")
xs = R.std(1)
print("block      mkt_mean_bp  mkt_daily_std  mean_xs_dispersion  mean_pairwise_corr  pooled_asset_std")
for a, b in six:
    C = np.corrcoef(R[a:b].T)
    print(f"{a:4d}-{b-1:4d} {mk[a:b].mean()*1e4:11.2f} {mk[a:b].std():14.5f} {xs[a:b].mean():19.5f} {C[np.triu_indices(N,1)].mean():19.4f} {R[a:b].std():17.5f}")
roll = np.array([R[t - 60 : t].std() for t in range(60, T + 1, 20)])
print(f"60-day rolling pooled std of returns: min={roll.min():.5f} max={roll.max():.5f} ratio={roll.max()/roll.min():.2f}")
h1, h2 = R[:750], R[750:]
print(f"Levene test equal variance, first half vs second half pooled returns: p={stats.levene(h1.ravel(), h2.ravel())[1]:.4f}")
print(f"per-asset vol, Spearman first half vs second half = {stats.spearmanr(h1.std(0), h2.std(0))[0]:+.4f}")
print(f"per-asset mean return, Spearman first half vs second half = {stats.spearmanr(h1.mean(0), h2.mean(0))[0]:+.4f} (p={stats.spearmanr(h1.mean(0), h2.mean(0))[1]:.3f})")
b1 = np.array([np.polyfit(mk[:750], h1[:, i], 1)[0] for i in range(N)])
b2 = np.array([np.polyfit(mk[750:], h2[:, i], 1)[0] for i in range(N)])
print(f"per-asset market beta: min={b1.min():.3f} max={b1.max():.3f} (first half); Spearman first vs second half = {stats.spearmanr(b1, b2)[0]:+.4f}")

print("\n== H FEATURE LEVEL / SCALE DRIFT: pooled mean and std by third ==")
print("feat   mean(0-499) mean(500-999) mean(1000-1499) | std(0-499) std(500-999) std(1000-1499)")
for k in range(F):
    print(f"f{k:02d} " + " ".join(f"{X[a:b, :, k].mean():+12.4f}" for a, b in blocks) + " | " + " ".join(f"{X[a:b, :, k].std():10.4f}" for a, b in blocks))
print("first 20 days vs rest, pooled std of each feature (start-up transient check):")
print(" ".join(f"f{k:02d} {X[:20, :, k].std():.3f}/{X[20:, :, k].std():.3f}" for k in range(F)))

print("\n== I DO FEATURES ECHO KNOWN RETURNS OR EACH OTHER'S PAST? ==")
past5 = np.array([R[t - 5 : t].sum(0) for t in range(5, T)])
past21 = np.array([R[t - 21 : t].sum(0) for t in range(21, T)])
pvol = np.array([R[t - 21 : t].std(0) for t in range(21, T)])
print("feat  IC_vs_past5d_return(t)  IC_vs_past21d_return(t)  IC_vs_past21d_vol(t)  IC_of_|feature|_vs_|demeaned fwd return|(t)")
for k in range(F):
    a = ms(daily_ic(X[5:, :, k], past5))
    b = ms(daily_ic(X[21:, :, k], past21))
    c = ms(daily_ic(X[21:, :, k], pvol))
    e = ms(daily_ic(np.abs(X[:, :, k] - X[:, :, k].mean(1, keepdims=True)), np.abs(Rd)))
    print(f"f{k:02d}   {a[0]:+.4f}({a[1]:+5.1f})        {b[0]:+.4f}({b[1]:+5.1f})         {c[0]:+.4f}({c[1]:+5.1f})        {e[0]:+.4f}({e[1]:+5.1f})")
print("f03 vs f06 lead/lag (mean daily Spearman): " + " ".join(f"f03[t]~f06[t{h:+d}]={(ms(daily_ic(X[max(0,-h):T-max(0,h), :, 3], X[max(0,h):T-max(0,-h), :, 6]))[0]):+.3f}" for h in (-5, -1, 0, 1, 5)))
res = X[:, :, 6] - 0.0
ic3, ic6 = ICs[3], ICs[6]
print(f"daily IC series of f03 and f06: correlation = {np.corrcoef(ic3, ic6)[0,1]:+.4f}")
# partial: residualise f06 on f03 per day and vice versa
def resid(a, b):
    a = a - a.mean(1, keepdims=True); b = b - b.mean(1, keepdims=True)
    beta = (a * b).sum(1, keepdims=True) / (b * b).sum(1, keepdims=True)
    return a - beta * b
p63 = ms(daily_ic(resid(X[:, :, 6], X[:, :, 3]), R))
p36 = ms(daily_ic(resid(X[:, :, 3], X[:, :, 6]), R))
print(f"IC of f06 residualised on f03 = {p63[0]:+.4f} (t={p63[1]:+.1f}); IC of f03 residualised on f06 = {p36[0]:+.4f} (t={p36[1]:+.1f})")

print("\n== J DAILY CHANGE OF RANK-PROPORTIONAL WEIGHTS PER FEATURE (own computation, gross 1; a property of feature persistence, not an evaluator metric) ==")
for k in range(F):
    r = rank_rows(X[:, :, k])
    w = r - r.mean(1, keepdims=True)
    w /= np.abs(w).sum(1, keepdims=True)
    ch = np.abs(w[1:] - w[:-1]).sum(1)
    print(f"f{k:02d}: mean sum|w[t]-w[t-1]| = {ch.mean():.4f} (median {np.median(ch):.4f}, p95 {np.percentile(ch,95):.4f})")

print("\n== K PERIODICITY: label IC of f03 and market return by t mod 5 ==")
for m in range(5):
    sel = np.arange(T) % 5 == m
    print(f"t mod 5 = {m}: market mean bp {mk[sel].mean()*1e4:+.2f} (se {mk[sel].std()/np.sqrt(sel.sum())*1e4:.2f}); f03 IC {ICs[3][sel].mean():+.4f}; xs dispersion {xs[sel].mean():.5f}")
