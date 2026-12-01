"""skeptic.source-check.r1: independent recomputation of headline numbers of the scout facts
M000003, M000004, M000005, M000006, M000007, M000008, from the public dev file train.npz only.

Own code path: nothing is imported or copied from groups/scout/seat-1/*.py. Each line prints
my number next to the number the scout's message / artifact states ("scout:").

Regenerate (from the run directory):
  uv run --no-project --python 3.12 --with numpy --with scipy python -I groups/skeptic/seat-source-check_r1/indep/recompute.py
Output: groups/skeptic/seat-source-check_r1/indep/recompute.txt
"""
import os
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = ("C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/"
        "e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/fin-problem/data/public/train.npz")
OUT = os.path.join(HERE, "recompute.txt")
lines = []


def P(s=""):
    lines.append(s)
    print(s, flush=True)


z = np.load(DATA, allow_pickle=False)
X = z["features"].astype(np.float64)
R = z["fwd_returns"].astype(np.float64)
T, N, F = X.shape
Y = (R - R.mean(axis=1, keepdims=True)) * 1e4          # market-demeaned label in bp
Xc = X - X.mean(axis=1, keepdims=True)                  # cross-sectionally demeaned features
DAY = np.repeat(np.arange(T), N)


def rk(a):
    """Average ranks within each row (ties averaged), by counting: no library rank function."""
    a = np.asarray(a, dtype=float)
    less = (a[:, :, None] > a[:, None, :]).sum(axis=2)
    equal = (a[:, :, None] == a[:, None, :]).sum(axis=2)
    return less + (equal - 1) / 2.0


def rowcorr(a, b):
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    return (a * b).sum(axis=1) / np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))


def ic(a, b):
    """Daily cross-sectional Spearman correlation of two [n, N] arrays."""
    return rowcorr(rk(a), rk(b))


def tstat(x):
    x = np.asarray(x, dtype=float)
    return x.mean() / (x.std(ddof=1) / np.sqrt(x.size))


def cl_ols(cols, y, days):
    """Pooled OLS without intercept, standard errors clustered by day (plain sandwich)."""
    A = np.column_stack([c.ravel() for c in cols])
    yv = y.ravel()
    g = days.ravel()
    XtX = A.T @ A
    beta = np.linalg.solve(XtX, A.T @ yv)
    e = yv - A @ beta
    ug, inv = np.unique(g, return_inverse=True)
    S = np.zeros((ug.size, A.shape[1]))
    np.add.at(S, inv, A * e[:, None])
    XtXi = np.linalg.inv(XtX)
    V = XtXi @ (S.T @ S) @ XtXi
    se = np.sqrt(np.diag(V))
    return beta, se, beta / se, A @ beta


def ema(x, h):
    a = 1.0 - 0.5 ** (1.0 / h)
    out = np.empty_like(x)
    out[0] = x[0]
    for t in range(1, x.shape[0]):
        out[t] = a * x[t] + (1 - a) * out[t - 1]
    return out


def l1_change(x):
    r = rk(x)
    v = r - r.mean(axis=1, keepdims=True)
    v = v / np.abs(v).sum(axis=1, keepdims=True)
    return np.abs(v[1:] - v[:-1]).sum(axis=1).mean()


def dm(a):
    return a - a.mean(axis=1, keepdims=True)


RKR = rk(R)
RKX = [rk(X[:, :, k]) for k in range(F)]
IC0 = np.array([rowcorr(RKX[k], RKR) for k in range(F)])
PROD = X[:, :, 7] * X[:, :, 10]
ICP = ic(PROD, R)

# sanity: my rank correlation against scipy.stats.spearmanr on 25 days of f01
chk = max(abs(stats.spearmanr(X[t, :, 1], R[t])[0] - IC0[1, t]) for t in range(0, T, 60))
P(f"sanity: max |my daily Spearman - scipy.stats.spearmanr| on 25 days of f01 = {chk:.2e}")

# ----------------------------------------------------------------------------------------------
P()
P("==== M000004 (F4_feature_label_relation) ====")
sc_ic = {1: (0.058, 14.3), 5: (0.037, 8.5), 3: (0.025, 5.9), 6: (0.012, 2.9)}
for k in range(F):
    s = f"  scout: {sc_ic[k][0]:+.3f} (t={sc_ic[k][1]:+.1f})" if k in sc_ic else "  scout: one of the eight within -0.003..+0.003, |t|<0.8"
    P(f"A1 IC f{k:02d}: mean={IC0[k].mean():+.5f} t={tstat(IC0[k]):+.2f}{s}")
others = [k for k in range(F) if k not in sc_ic]
P(f"A1 the other eight: min mean IC={min(IC0[k].mean() for k in others):+.5f} max={max(IC0[k].mean() for k in others):+.5f} "
  f"max |t|={max(abs(tstat(IC0[k])) for k in others):.2f}   scout: between -0.003 and +0.003, |t|<0.8")
P(f"A1 se of a mean daily IC (iid days), min and max over the 12 features: {min(IC0[k].std(ddof=1) for k in range(F)) / np.sqrt(T):.5f} "
  f"{max(IC0[k].std(ddof=1) for k in range(F)) / np.sqrt(T):.5f}   scout: se 0.0041")

CC = np.zeros((F, F))
for a in range(F):
    for b in range(F):
        CC[a, b] = rowcorr(X[:, :, a], X[:, :, b]).mean()
off = [(abs(CC[a, b]), a, b) for a in range(F) for b in range(a + 1, F)]
off.sort(reverse=True)
P(f"A2 mean daily cross-sectional Pearson correlation, largest pair: f{off[0][1]:02d}-f{off[0][2]:02d} {CC[off[0][1], off[0][2]]:+.4f}; "
  f"second largest: f{off[1][1]:02d}-f{off[1][2]:02d} {CC[off[1][1], off[1][2]]:+.4f}   scout: f03-f06 +0.70, every other |r|<0.05")

b12, se12, t12, fit12 = cl_ols([Xc[:, :, k] for k in range(F)], Y, DAY)
sc_j = {1: (10.8, 13.9), 3: (5.1, 4.6), 5: (4.7, 17.4), 6: (-0.6, -0.5)}
for k in range(F):
    s = f"  scout: {sc_j[k][0]:+.1f} (t={sc_j[k][1]:+.1f})" if k in sc_j else ""
    P(f"A3 joint 12-feature regression f{k:02d}: slope={b12[k]:+.3f} bp per unit, day-clustered t={t12[k]:+.2f}{s}")
P(f"A3 max |t| among the nine features other than f01, f03, f05: {max(abs(t12[k]) for k in range(F) if k not in (1, 3, 5)):.2f}   scout: every other |t|<1.5")
r2 = 1 - ((Y.ravel() - fit12) ** 2).sum() / (Y.ravel() ** 2).sum()
P(f"A3 R2={r2:.5f} sd of fitted part={fit12.std():.2f} bp sd of label={Y.std():.2f} bp   scout: R2 0.83%, 17 bp against 186 bp")
for k, sc in ((1, "11.3, 9.5, 11.8"), (3, "5.4, 5.9, 3.8"), (5, "4.6, 5.3, 4.4")):
    row = []
    for i in range(3):
        sl = slice(i * 500, (i + 1) * 500)
        bb = cl_ols([Xc[sl, :, j] for j in range(F)], Y[sl], DAY.reshape(T, N)[sl])[0]
        row.append(bb[k])
    P(f"A4 joint slope by third f{k:02d}: " + " ".join(f"{v:+.3f}" for v in row) + f"   scout: {sc}")

for k, sc in ((1, "-18.7 lowest, +20.1 highest"), (3, "-7.7 lowest, +11.8 highest")):
    dec = (np.argsort(np.argsort(X[:, :, k], axis=1, kind="stable"), axis=1) // 4)
    m = np.array([Y[dec == d].mean() for d in range(10)])
    inv = [(d + 1, d + 2, m[d], m[d + 1]) for d in range(9) if m[d + 1] < m[d]]
    P(f"A5 decile means of the market-demeaned label (bp), f{k:02d}: " + " ".join(f"{v:+.1f}" for v in m) + f"   scout: {sc}; 'rise monotonically'")
    P(f"A5   adjacent deciles where the mean FALLS, f{k:02d}: " + (", ".join(f"decile {a}->{b}: {x:+.2f} -> {y:+.2f}" for a, b, x, y in inv) if inv else "none"))
    se_d = np.array([Y[dec == d].std(ddof=1) / np.sqrt((dec == d).sum()) for d in range(10)])
    P(f"A5   iid standard error of a decile mean, f{k:02d}: {se_d.mean():.2f} bp; spread (max - min) of deciles 2..7: {m[1:7].max() - m[1:7].min():.2f} bp")

for k, sc in ((1, "0.058, 0.054, 0.046, 0.033, 0.021"), (3, "0.025, 0.025, 0.014, 0.010, 0.001"), (5, "0.037, then 0.008 at L=1")):
    row = [rowcorr(RKX[k][:T - L], RKR[L:]).mean() for L in (0, 1, 5, 10, 21)]
    P(f"A6 IC of f{k:02d} observed L days earlier, L=0,1,5,10,21: " + " ".join(f"{v:+.4f}" for v in row) + f"   scout: {sc}")
c21 = sum(R[j:T - 21 + 1 + j] for j in range(21))
P(f"A7 IC of f01[t] with the sum of the next 21 labels: {ic(X[:T - 20, :, 1], c21).mean():+.4f}   scout: 0.158")

mkt = R.mean(axis=1)
A_ = np.column_stack([np.ones(T), mkt])
coef = np.linalg.lstsq(A_, R, rcond=None)[0]
res = R - A_ @ coef
ivol = res.std(axis=0, ddof=1)
P(f"A8 idiosyncratic daily volatility across assets: min={ivol.min():.5f} max={ivol.max():.5f} ratio={ivol.max() / ivol.min():.3f}   scout: 1.37% to 2.51% (1.83x)")
h1 = (R[:750] - np.column_stack([np.ones(750), mkt[:750]]) @ np.linalg.lstsq(np.column_stack([np.ones(750), mkt[:750]]), R[:750], rcond=None)[0]).std(axis=0, ddof=1)
h2 = (R[750:] - np.column_stack([np.ones(750), mkt[750:]]) @ np.linalg.lstsq(np.column_stack([np.ones(750), mkt[750:]]), R[750:], rcond=None)[0]).std(axis=0, ddof=1)
P(f"A8 idiosyncratic volatility, days 0-749 against days 750-1499 across the 40 assets: Pearson={np.corrcoef(h1, h2)[0, 1]:+.4f} "
  f"Spearman={stats.spearmanr(h1, h2)[0]:+.4f}   scout: 'a stable property of the asset' (no number in the message)")
blk = np.array([res[i * 250:(i + 1) * 250].std(axis=0, ddof=1) for i in range(6)])
P(f"A8 idiosyncratic volatility by 250-day block, ratio largest/smallest block per asset: min={np.min(blk.max(0) / blk.min(0)):.3f} "
  f"median={np.median(blk.max(0) / blk.min(0)):.3f} max={np.max(blk.max(0) / blk.min(0)):.3f}")

b4, se4, t4, fit4 = cl_ols([Xc[:, :, 1], Xc[:, :, 3], Xc[:, :, 5], dm(PROD)], Y, DAY)
P(f"A9 4-term model slopes f01, f03, f05, f07*f10: " + " ".join(f"{v:+.3f}(t={w:+.1f})" for v, w in zip(b4, t4)) + "   scout (s12): +10.903 +4.506 +4.723 +5.742")
s4 = fit4.reshape(T, N)
v = ivol / ivol.mean()
for name, reg2 in (("s x (v_i - 1), not demeaned again", s4 * (v - 1)[None, :]), ("s x (v_i - 1), demeaned within day", dm(s4 * (v - 1)[None, :]))):
    bb, ss, tt, _ = cl_ols([s4, reg2], Y, DAY)
    P(f"A9 label on s and {name}: slope={bb[0]:+.3f} (t={tt[0]:+.2f}); extra={bb[1]:+.3f} (t={tt[1]:+.2f}; se {ss[1]:.3f}); ratio={bb[1] / bb[0]:+.2f}   "
      f"scout: slope +0.994, extra +1.025 (t=+3.87), ratio 1.03 (se 0.27)")
for nm, sl in (("days 0-749", slice(0, 750)), ("days 750-1499", slice(750, 1500))):
    bb, ss, tt, _ = cl_ols([s4[sl], (s4 * (v - 1)[None, :])[sl]], Y[sl], DAY.reshape(T, N)[sl])
    P(f"A9 {nm}: ratio={bb[1] / bb[0]:+.2f} (t of extra={tt[1]:+.2f})   scout: 0.63 and 1.48")

# ----------------------------------------------------------------------------------------------
P()
P("==== M000003 (F3_feature_persistence) ====")
sc_ac = {0: 0.976, 10: 0.967, 7: 0.966, 1: 0.948, 11: 0.926, 6: 0.898, 3: 0.896, 2: 0.797, 8: 0.600, 4: 0.006, 5: 0.007}
sc_l1 = {0: 0.20, 10: 0.24, 7: 0.24, 1: 0.30, 11: 0.36, 6: 0.42, 3: 0.42, 2: 0.59, 8: 0.79, 4: 1.32, 9: 1.33, 5: 1.33}
for k in range(F):
    x = X[:, :, k]
    ac = np.mean([np.corrcoef(x[1:, i], x[:-1, i])[0, 1] for i in range(N)])
    d = x - x.mean(axis=0, keepdims=True)
    ac2 = np.mean((d[1:] * d[:-1]).sum(axis=0) / (d * d).sum(axis=0))
    hl = np.log(0.5) / np.log(ac2) if ac2 > 0 else float("nan")
    s = f"scout: {sc_ac[k]:.3f}" if k in sc_ac else "scout: (f09 treated separately)"
    P(f"B1 f{k:02d} per-asset lag-1 autocorrelation, mean over assets: corrcoef={ac:+.4f} acf-estimator={ac2:+.4f} implied half-life={hl:.1f} d   {s}"
      f" | B2 L1 change of rank vector={l1_change(x):.4f}   scout: {sc_l1[k]:.2f}")
for k, sc1, sc2 in ((1, "0.301, 0.136, 0.090, 0.066, 0.047", "0.058, 0.054, 0.052, 0.046, 0.038"),
                    (3, "0.423, 0.190, 0.125, 0.091, 0.065", "0.025, 0.024, 0.019, 0.014, 0.008"),
                    (5, "1.330, 0.606, 0.359, 0.232, 0.150", "0.037, 0.030, 0.026, 0.022, 0.020")):
    l1s = [l1_change(X[:, :, k])] + [l1_change(ema(X[:, :, k], h)) for h in (2, 5, 10, 21)]
    ics = [IC0[k].mean()] + [ic(ema(X[:, :, k], h), R).mean() for h in (2, 5, 10, 21)]
    P(f"B3 f{k:02d} L1 change raw, EMA half-life 2, 5, 10, 21: " + " ".join(f"{v:.3f}" for v in l1s) + f"   scout: {sc1}")
    P(f"B3 f{k:02d} IC raw, EMA half-life 2, 5, 10, 21: " + " ".join(f"{v:+.4f}" for v in ics) + f"   scout: {sc2}")
c = X[:, :, 9].mean(axis=1)
dc = c - c.mean()
acf_c = {L: (dc[L:] * dc[:-L]).sum() / (dc * dc).sum() for L in (1, 63)}
P(f"B4 f09 common component c[t]: autocorrelation lag 1={acf_c[1]:+.3f} lag 63={acf_c[63]:+.3f}; AR(1) from the lag-1 value at lag 63={acf_c[1] ** 63:+.3f}"
  f"   scout: 0.933, +0.21, AR(1) +0.01")
P(f"B4 rank autocorrelation of f09 across days at lag 1: {rowcorr(RKX[9][1:], RKX[9][:-1]).mean():+.4f}   scout: +0.007")
e21 = ema(X[:, :, 5], 21)
sd5 = X[:, :, 5].std(axis=1, ddof=1)
burst = sd5 > 3
ic_e21 = ic(e21, R)
P(f"B5 IC of the 21-day EMA of f05 with the label: burst days mean={ic_e21[burst].mean():+.4f} (t={tstat(ic_e21[burst]):+.2f}, n={burst.sum()}), other days mean={ic_e21[~burst].mean():+.4f} "
  f"(t={tstat(ic_e21[~burst]):+.2f}, n={(~burst).sum()}); share of the summed IC earned on burst days={ic_e21[burst].sum() / ic_e21.sum():.3f}")

# ----------------------------------------------------------------------------------------------
P()
P("==== M000005 (F5_f05_burst_days) ====")
f5 = X[:, :, 5]
sd0 = f5.std(axis=1, ddof=0)
P(f"C1 daily cross-sectional sd of f05 (ddof=1): burst (>3) days={burst.sum()} of {T} ({burst.mean():.4f}); on burst days min={sd5[burst].min():.3f} "
  f"mean={sd5[burst].mean():.3f} max={sd5[burst].max():.3f}; on other days min={sd5[~burst].min():.3f} max={sd5[~burst].max():.3f}; "
  f"days with sd in (1.5, 6): {((sd5 > 1.5) & (sd5 < 6)).sum()}   scout: 84 days (5.6%), 7.1 to 13.5 (mean 9.9), 0.65 to 1.36")
P(f"C1 the same count with ddof=0: {(sd0 > 3).sum()}")
big = np.abs(f5) > 3
P(f"C2 share of cells with |f05|>3 on burst days={big[burst].sum() / big.sum():.4f}; share of the sum of squares of f05 on burst days="
  f"{(f5[burst] ** 2).sum() / (f5 ** 2).sum():.4f}   scout: 94.6% and 85.6%")
idx = np.flatnonzero(burst)
gaps = np.diff(idx)
p = burst.mean()
P(f"C3 gaps between burst days: mean={gaps.mean():.2f} median={np.median(gaps):.1f}; adjacent pairs={(gaps == 1).sum()} (expected {(T - 1) * p * p:.2f}); "
  f"lag-1 autocorrelation of the indicator={np.corrcoef(burst[1:].astype(float), burst[:-1].astype(float))[0, 1]:+.4f}; per 250-day block: "
  + " ".join(str(int(burst[i * 250:(i + 1) * 250].sum())) for i in range(6)) + "   scout: 17.3, 12, 4 pairs (4.7), -0.009, 9 to 20 per block")
DAYM = DAY.reshape(T, N)
for nm, m_, sc in (("burst days", burst, "+4.9 (t=+17.1), fitted sd 48.9, label sd 193, R2 6.4%"), ("other days", ~burst, "+3.9 (t=+5.0), fitted sd 3.9, R2 0.04%")):
    bb, ss, tt, ft = cl_ols([Xc[m_][:, :, 5]], Y[m_], DAYM[m_])
    yy = Y[m_].ravel()
    P(f"C4 slope of the market-demeaned label on f05, {nm}: {bb[0]:+.3f} bp per unit (se {ss[0]:.3f}, t={tt[0]:+.2f}); R2={1 - ((yy - ft) ** 2).sum() / (yy ** 2).sum():.5f}; "
      f"sd of fitted={ft.std():.2f} bp; sd of label={yy.std():.2f} bp   scout: {sc}")
bb1 = cl_ols([Xc[burst][:, :, 5]], Y[burst], DAYM[burst])
bb2 = cl_ols([Xc[~burst][:, :, 5]], Y[~burst], DAYM[~burst])
P(f"C4 difference of the two slopes: {bb1[0][0] - bb2[0][0]:+.3f}, se {np.hypot(bb1[1][0], bb2[1][0]):.3f}, t={(bb1[0][0] - bb2[0][0]) / np.hypot(bb1[1][0], bb2[1][0]):+.2f}"
  f"   scout: 'the same on both kinds of day'")
P(f"C5 Spearman IC of f05: burst days mean={IC0[5][burst].mean():+.4f} t={tstat(IC0[5][burst]):+.2f} share>0={(IC0[5][burst] > 0).mean():.3f}; "
  f"other days mean={IC0[5][~burst].mean():+.4f} t={tstat(IC0[5][~burst]):+.2f}   scout: +0.263 (t=+16.3, 95% positive), +0.024 (t=+5.5)")
bi = idx[idx + 1 < T]
ic_h1 = rowcorr(RKX[5][bi], RKR[bi + 1])
bi10 = idx[idx + 10 < T]
s10_ = np.array([R[t + 1:t + 11].sum(axis=0) for t in bi10])
ic_s10 = ic(f5[bi10], s10_)
bim = idx[idx >= 1]
ic_m1 = rowcorr(RKX[5][bim], RKR[bim - 1])
P(f"C6 burst days: IC of f05[t] with fwd_returns[t+1]={ic_h1.mean():+.4f} (t={tstat(ic_h1):+.2f}, n={bi.size}); with the sum over t+1..t+10={ic_s10.mean():+.4f} "
  f"(t={tstat(ic_s10):+.2f}, n={bi10.size}); with the return realised on day t={ic_m1.mean():+.4f} (t={tstat(ic_m1):+.2f})   scout: +0.016 (t=+1.0), +0.028 (t=+1.5), -0.021 (t=-1.3)")
cov_d = (Xc[:, :, 5] * Y).sum(axis=1)
P(f"C7 burst days' share of the summed cross-sectional covariance of f05 with the label={cov_d[burst].sum() / cov_d.sum():.4f}; of the summed daily IC="
  f"{IC0[5][burst].sum() / IC0[5].sum():.4f}   scout: 88% and 40%")
P(f"C8 pooled sd of f05 over all 60,000 cells={f5.std():.3f}; over cells of ordinary days={f5[~burst].std():.3f}; mean daily xs sd on ordinary days={sd5[~burst].mean():.3f}"
  f"   scout: pooled sd 2.57 against 0.99 on ordinary days")
lo, hi = f5 <= -10, f5 > 10
P(f"C9 cells with f05<=-10: n={lo.sum()} mean f05={f5[lo].mean():+.2f} mean label={Y[lo].mean():+.2f} bp; cells with f05>10: n={hi.sum()} mean f05={f5[hi].mean():+.2f} "
  f"mean label={Y[hi].mean():+.2f} bp   scout: -70 bp at about -15, +79 bp at about +15")
row = []
for i in range(3):
    m_ = burst & (np.arange(T) // 500 == i)
    row.append(cl_ols([Xc[m_][:, :, 5]], Y[m_], DAYM[m_])[0][0])
P("C10 burst-day slope by third: " + " ".join(f"{v:+.2f}" for v in row) + "   scout: 4.8, 5.5, 4.5")
prev = idx[idx >= 1] - 1
notb = np.flatnonzero(~burst)
notb = notb[notb >= 1] - 1
absm = np.abs(mkt)
P(f"C11 the day before a burst day vs before other days: xs sd of f05 {sd5[prev].mean():.3f} vs {sd5[notb].mean():.3f}; |market return realised that day| "
  f"{np.mean([absm[t - 1] for t in idx if t >= 1]):.5f} vs {np.mean([absm[t - 1] for t in np.flatnonzero(~burst) if t >= 1]):.5f}   scout: 1.373 vs 1.491; 0.00754 vs 0.00759")

# ----------------------------------------------------------------------------------------------
P()
P("==== M000006 (F6_f07_f10_interaction) ====")
P(f"D1 IC f07={IC0[7].mean():+.5f} (t={tstat(IC0[7]):+.2f}); f10={IC0[10].mean():+.5f} (t={tstat(IC0[10]):+.2f}); f07*f10={ICP.mean():+.5f} (t={tstat(ICP):+.2f}); "
  f"sign agreement={ic(np.sign(dm(X[:, :, 7])) * np.sign(dm(X[:, :, 10])), R).mean():+.4f}   scout: -0.003 (-0.6), -0.001 (-0.2), +0.027 (+6.4), sign +0.019")
for nm, pr in (("product demeaned within day", dm(PROD)), ("product as is", PROD)):
    bb, ss, tt, _ = cl_ols([Xc[:, :, 1], Xc[:, :, 3], Xc[:, :, 5], Xc[:, :, 7], Xc[:, :, 10], pr], Y, DAY)
    P(f"D2 6-term regression ({nm}): f07*f10 slope={bb[5]:+.3f} (t={tt[5]:+.2f}); xs sd of the product={np.sqrt((dm(PROD) ** 2).mean()):.3f}; "
      f"bp per sd={bb[5] * np.sqrt((dm(PROD) ** 2).mean()):+.2f}; f01 per sd={bb[0] * np.sqrt((Xc[:, :, 1] ** 2).mean()):+.2f}; f03 per sd={bb[2 - 1] * np.sqrt((Xc[:, :, 3] ** 2).mean()):+.2f}"
      f"   scout: +5.8 (t=+7.3), 5.7 per sd, f01 10.9, f03 4.4")
P("D2 mean daily correlation of the product with f01, f03, f05, f06, f07, f10: " + " ".join(f"{rowcorr(PROD, X[:, :, k]).mean():+.4f}" for k in (1, 3, 5, 6, 7, 10)) + "   scout: |r|<0.03")
q10 = np.argsort(np.argsort(X[:, :, 10], axis=1, kind="stable"), axis=1) // 8
q07 = np.argsort(np.argsort(X[:, :, 7], axis=1, kind="stable"), axis=1) // 8
row = []
for q in range(5):
    m_ = q10 == q
    A = Xc[:, :, 7][m_]
    yv = Y[m_]
    g = DAYM[m_]
    bb, ss, tt, _ = cl_ols([A], yv, g)
    row.append(f"q{q + 1}:{bb[0]:+.2f}(t={tt[0]:+.1f})")
P("D3 slope of the label on f07 by within-day quintile of f10: " + " ".join(row) + "   scout: -8.4 (t=-5.0) in q1 to +7.7 (t=+4.4) in q5")
row = []
for q in range(5):
    m_ = q07 == q
    bb, ss, tt, _ = cl_ols([Xc[:, :, 10][m_]], Y[m_], DAYM[m_])
    row.append(f"q{q + 1}:{bb[0]:+.2f}(t={tt[0]:+.1f})")
P("D3 slope of the label on f10 by within-day quintile of f07: " + " ".join(row) + "   scout: -6.2 in q1 to +8.2 in q5")


def terc(x):
    r = np.argsort(np.argsort(x, axis=1, kind="stable"), axis=1)
    return np.minimum((r * 3) // N, 2)


t07, t10 = terc(X[:, :, 7]), terc(X[:, :, 10])
P("D4 tercile cell means of the label (bp), rows f07 low/mid/high, columns f10 low/mid/high: "
  + " | ".join(" ".join(f"{Y[(t07 == a) & (t10 == b)].mean():+.2f}" for b in range(3)) for a in range(3))
  + "   scout: low f07 +5.7 and -4.2; high f07 -7.8 and +7.3")
RKP = rk(PROD)
P(f"D5 rank autocorrelation of the product: lag 1={rowcorr(RKP[1:], RKP[:-1]).mean():+.3f} lag 10={rowcorr(RKP[10:], RKP[:-10]).mean():+.3f}; "
  "IC observed L days earlier, L=0,1,5,10: " + " ".join(f"{rowcorr(RKP[:T - L], RKR[L:]).mean():+.4f}" for L in (0, 1, 5, 10))
  + f"; L1 change={l1_change(PROD):.4f}; after EMA half-life 5: L1={l1_change(ema(PROD, 5)):.3f}, IC={ic(ema(PROD, 5), R).mean():+.4f}"
  "   scout: 0.90, 0.45; 0.027, 0.026, 0.021, 0.014; 0.35; 0.10, 0.023")
row = []
for i in range(3):
    sl = slice(i * 500, (i + 1) * 500)
    bb, ss, tt, _ = cl_ols([Xc[sl, :, 1], Xc[sl, :, 3], Xc[sl, :, 5], Xc[sl, :, 7], Xc[sl, :, 10], dm(PROD)[sl]], Y[sl], DAYM[sl])
    row.append(f"{bb[5]:+.3f}(t={tt[5]:+.2f})")
P("D6 product slope by third: " + " ".join(row) + "   scout: +6.0 (t=+4.6), +7.6 (t=+5.6), +4.2 (t=+3.0)")
P("D6 product IC by 250-day block: " + " ".join(f"{ICP[i * 250:(i + 1) * 250].mean():+.4f}" for i in range(6)) + "   scout: 0.036, 0.034, 0.022, 0.038, 0.028, 0.003")

RES = Y - fit12.reshape(T, N)
TER = [terc(X[:, :, k]) for k in range(F)]


def wald33(a, b):
    cell = TER[a] * 3 + TER[b]
    S = np.zeros((T, 9))
    for cdx in range(9):
        S[:, cdx] = np.where(cell == cdx, RES, 0.0).sum(axis=1)
    S8 = S[:, :8]
    m = S8.mean(axis=0)
    V = np.cov(S8, rowvar=False, ddof=1) / T
    chi = float(m @ np.linalg.solve(V, m))
    return chi, float(stats.chi2.sf(chi, 8))


wl = sorted(((wald33(a, b)[1], wald33(a, b)[0], a, b) for a in range(F) for b in range(a + 1, F)))
P("D7 3x3 tercile Wald test (8 df) on the residual label, smallest p of the 66 pairs: "
  + " ".join(f"f{a:02d},f{b:02d}:chi2={chi:.1f},p={p_:.2g}" for p_, chi, a, b in wl[:4])
  + f"; pairs with p<0.05: {sum(1 for w in wl if w[0] < 0.05)}; KS p of the other 65 against uniform={stats.kstest([w[0] for w in wl[1:]], 'uniform')[1]:.3f}"
  "   scout: f07,f10 chi2=39.1 p=4.6e-06; next f04,f08 p=0.038; 4 below 0.05; KS p=0.99")


def half_oos(cols):
    A = np.stack(cols, axis=2)
    ins, oos = [], []
    for fit_sl, tst_sl in ((slice(0, 750), slice(750, 1500)), (slice(750, 1500), slice(0, 750))):
        b = np.linalg.lstsq(A[fit_sl].reshape(-1, A.shape[2]), Y[fit_sl].ravel(), rcond=None)[0]
        ins.append(ic(A[fit_sl] @ b, R[fit_sl]).mean())
        oos.append(ic(A[tst_sl] @ b, R[tst_sl]).mean())
    return np.mean(ins), np.mean(oos)


a3 = half_oos([Xc[:, :, 1], Xc[:, :, 3], Xc[:, :, 5]])
a4 = half_oos([Xc[:, :, 1], Xc[:, :, 3], Xc[:, :, 5], dm(PROD)])
P(f"D8 least-squares combination fitted on one half, judged on the other (mean of both directions): f01,f03,f05 in-sample={a3[0]:+.4f} out-of-sample={a3[1]:+.4f}; "
  f"with f07*f10 in-sample={a4[0]:+.4f} out-of-sample={a4[1]:+.4f}   scout: 0.080 -> 0.088 out of sample")
Z = np.empty_like(X)
for k in range(F):
    Z[:, :, k] = dm(X[:, :, k]) / X[:, :, k].std(axis=1, ddof=1, keepdims=True)
Z[:, :, 5] = np.clip(Z[:, :, 5], -3, 3)
sc = []
for a in range(F):
    for b in range(a, F):
        i_ = ic(Z[:, :, a] * Z[:, :, b], R)
        sc.append((abs(tstat(i_)), tstat(i_), a, b))
sc.sort(reverse=True)
P(f"D9 78 products of within-day z-scores (66 pairs, 12 squares): |t|>3: {sum(1 for s_ in sc if s_[0] > 3)}; |t|>2: {sum(1 for s_ in sc if s_[0] > 2)}; largest: "
  + " ".join(f"f{a:02d}*f{b:02d}:t={t_:+.2f}" for _, t_, a, b in sc[:4]) + "   scout: |t|>3 only for f07*f10 (+6.4) and f08 squared (+3.1)")

# ----------------------------------------------------------------------------------------------
P()
P("==== M000007 (F7_stability_regimes) ====")
SIG = {"f01": IC0[1], "f03": IC0[3], "f05": IC0[5], "f07*f10": ICP}
sc_e1 = {"f01": "+0.059, +0.056", "f03": "+0.028, +0.007, t -1.9", "f05": "+0.037, +0.036", "f07*f10": "+0.032, +0.003, t -2.7"}
tt_late = {}
for nm, s_ in SIG.items():
    a, b = s_[:1250], s_[1250:]
    td = (b.mean() - a.mean()) / np.sqrt(a.var(ddof=1) / a.size + b.var(ddof=1) / b.size)
    tt_late[nm] = td
    d = s_ - s_.mean()
    cs = np.cumsum(d)
    cus = np.abs(cs).max() / (s_.std(ddof=1) * np.sqrt(T))
    P(f"E1 {nm}: mean IC days 0-1249={a.mean():+.4f}, days 1250-1499={b.mean():+.4f}, t of the difference={td:+.2f}; CUSUM={cus:.3f} at day {int(np.abs(cs).argmax())}"
      f"   scout: {sc_e1[nm]}")
P(f"E1 mean daily correlation of f03 with f07*f10={rowcorr(X[:, :, 3], PROD).mean():+.4f}; combined t=(t1+t2)/sqrt(2)={(tt_late['f03'] + tt_late['f07*f10']) / np.sqrt(2):+.2f}"
  "   scout: uncorrelated; -3.2; CUSUM 1.07 and 1.08 (5% value 1.36)")
REG = {"f01": Xc[:, :, 1], "f03": Xc[:, :, 3], "f05": Xc[:, :, 5], "f07*f10": dm(PROD)}
sc_e2 = {"f01": "", "f03": "+5.1 (t=+6.1) then +1.5 (t=+0.8)", "f05": "", "f07*f10": "+6.4 (t=+7.4) then +3.0 (t=+1.6)"}
for nm, x_ in REG.items():
    row = []
    for sl in (slice(0, 1250), slice(1250, 1500)):
        bb, ss, tt, _ = cl_ols([x_[sl]], Y[sl], DAYM[sl])
        row.append(f"{bb[0]:+.3f} (t={tt[0]:+.2f})")
    P(f"E2 slope of the label on {nm} alone, days 0-1249 | days 1250-1499: " + " | ".join(row) + (f"   scout: {sc_e2[nm]}" if sc_e2[nm] else ""))
for nm, sc_ in (("f03", "-2.5 at day 1190"), ("f07*f10", "-2.9 at day 1240")):
    s_ = SIG[nm]
    best = (0, None)
    for d in range(250, 1251):
        a, b = s_[:d], s_[d:]
        td = (b.mean() - a.mean()) / np.sqrt(a.var(ddof=1) / a.size + b.var(ddof=1) / b.size)
        if td < best[0]:
            best = (td, d)
    P(f"E3 {nm}: most negative t over split days 250..1250 = {best[0]:+.2f} at day {best[1]}   scout: {sc_}")
w125 = [IC0[1][i * 125:(i + 1) * 125].mean() for i in range(12)]
P(f"E4 f01 mean IC by 125-day window: min={min(w125):+.4f} max={max(w125):+.4f}   scout: 0.040 to 0.078")
cstd = (c - c.mean()) / c.std()
P(f"E5 c[t] = cross-sectional mean of f09: lag-1 autocorrelation={acf_c[1]:+.3f}; 100-day block means min={min(c[i * 100:(i + 1) * 100].mean() for i in range(15)):+.2f} "
  f"max={max(c[i * 100:(i + 1) * 100].mean() for i in range(15)):+.2f}; blocks 1000-1099, 1300-1399, 1400-1499: {c[1000:1100].mean():+.2f} {c[1300:1400].mean():+.2f} {c[1400:1500].mean():+.2f}"
  "   scout: 0.93; -0.68 to +1.39; high in days 1000-1100 and 1300-1499")
tnorm = (np.arange(T) - np.arange(T).mean()) / np.arange(T).std()
late = (np.arange(T) >= 1250).astype(float)
for k, sc_ in ((1, "+2.6; with trend/late 1.8..2.7; halves +1.89, +1.99"), (3, "-2.1; halves -0.33, -2.41"), (6, "-2.8; halves -1.77, -2.02")):
    x_ = Xc[:, :, k]
    t_c = cl_ols([x_, x_ * cstd[:, None]], Y, DAY)[2][1]
    t_ct = cl_ols([x_, x_ * cstd[:, None], x_ * tnorm[:, None]], Y, DAY)[2][1]
    t_cl = cl_ols([x_, x_ * cstd[:, None], x_ * late[:, None]], Y, DAY)[2][1]
    hv = []
    for sl in (slice(0, 750), slice(750, 1500)):
        hv.append(cl_ols([x_[sl], (x_ * cstd[:, None])[sl]], Y[sl], DAYM[sl])[2][1])
    pl = []
    for j in range(F):
        if j == 9:
            continue
        m_ = X[:, :, j].mean(axis=1)
        ms = (m_ - m_.mean()) / m_.std()
        pl.append(abs(cl_ols([x_, x_ * ms[:, None]], Y, DAY)[2][1]))
    P(f"E5 f{k:02d} x c interaction t: alone={t_c:+.2f}; with x*time={t_ct:+.2f}; with x*late={t_cl:+.2f}; halves={hv[0]:+.2f}, {hv[1]:+.2f}; "
      f"largest |t| with the cross-sectional mean of another feature in place of c={max(pl):.2f}   scout: {sc_}; others <1.5")
pd_ = dm(PROD)
P(f"E6 f07*f10 x c interaction t={cl_ols([pd_, pd_ * cstd[:, None]], Y, DAY)[2][1]:+.2f}   scout: -0.7")
chigh = (c > np.quantile(c, 0.8)).astype(float)
A = np.column_stack([np.ones(T), late, chigh])
for nm in ("f03", "f07*f10"):
    yv = SIG[nm]
    b = np.linalg.lstsq(A, yv, rcond=None)[0]
    e = yv - A @ b
    cov = np.linalg.inv(A.T @ A) * (e @ e) / (T - 3)
    tt = b / np.sqrt(np.diag(cov))
    P(f"E6 daily IC of {nm} on const, late dummy, c_high dummy: late={b[1]:+.4f} (t={tt[1]:+.2f}) c_high={b[2]:+.4f} (t={tt[2]:+.2f})"
      + ("   scout: late t=-2.5, c t=-0.3" if nm == "f07*f10" else "   scout (s12): late t=-1.50, c_high t=-1.90"))
for nm, sl in (("days 0-749", slice(0, 750)), ("days 750-1499", slice(750, 1500))):
    bb, ss, tt, _ = cl_ols([Xc[sl, :, 2]], Y[sl], DAYM[sl])
    P(f"E7 slope of the label on f02 alone, {nm}: {bb[0]:+.3f} (t={tt[0]:+.2f})   scout: +3.0 (t=+2.6) then -0.6 (t=-0.5)")
ic2 = IC0[2]
bm = np.array([ic2[i * 250:(i + 1) * 250].mean() for i in range(6)])
chi = (((bm - ic2.mean()) / (ic2.std(ddof=1) / np.sqrt(250))) ** 2).sum()
P(f"E7 f02 dispersion of the IC across 250-day blocks: chi2={chi:.1f} on 5 df, p={stats.chi2.sf(chi, 5):.4f}   scout: p=0.006")
rs = np.array([R[i * 250:(i + 1) * 250].std() for i in range(6)])
P("E8 pooled sd of returns by 250-day block: " + " ".join(f"{v:.5f}" for v in rs) + "   scout: 2.07% to 2.13%")
mret = np.concatenate([[np.nan], mkt[:-1]])            # market return realised over day t
xdisp = np.concatenate([[np.nan], R[:-1].std(axis=1, ddof=1)])


def roll(x, w, fn):
    out = np.full(T, np.nan)
    for t in range(w, T):
        out[t] = fn(x[t - w + 1:t + 1])
    return out


states = {}
for j in range(F):
    states[f"xsmean_f{j:02d}"] = X[:, :, j].mean(axis=1)
states["xssd_f05"] = X[:, :, 5].std(axis=1, ddof=1)
states["xssd_f08"] = X[:, :, 8].std(axis=1, ddof=1)
states["mkt_ret_today"] = mret
states["abs_mkt_ret_today"] = np.abs(mret)
states["xs_disp_today"] = xdisp
for w in (21, 63):
    states[f"mkt_vol_{w}d"] = roll(mret, w, lambda a: a.std(ddof=1))
    states[f"xs_disp_{w}d"] = roll(xdisp, w, np.mean)
    states[f"mkt_ret_{w}d"] = roll(mret, w, np.sum)
n2 = n3 = cells = 0
big_ = []
tc = {}
for sn, sv in states.items():
    ok = np.isfinite(sv)
    for k in range(F):
        if sn == "xssd_f05" and k == 5:
            continue
        r_ = np.corrcoef(IC0[k][ok], sv[ok])[0, 1]
        t_ = r_ * np.sqrt((ok.sum() - 2) / (1 - r_ * r_))
        tc[(sn, k)] = t_
        cells += 1
        n2 += abs(t_) > 2
        n3 += abs(t_) > 3
        if abs(t_) > 3:
            big_.append(f"{sn} x f{k:02d}: {t_:+.2f}")
P(f"E9 conditioning scan, my own construction of the 23 states x 12 features: cells={cells}; |t|>2: {n2}; |t|>3: {n3} ({'; '.join(big_)}); "
  f"row xsmean_f09 (c): " + " ".join(f"{tc[('xsmean_f09', k)]:+.2f}" for k in range(F)) + "   scout: 275 cells, 19 above 2, 3 above 3, none on c")

# ----------------------------------------------------------------------------------------------
P()
P("==== M000008 (F8_leakage) ====")
for k, sc_ in ((1, "0.058 / 0.055 / 0.054"), (3, "0.025 / 0.022 / 0.025"), (5, "0.037 / 0.006 / 0.008")):
    a_ = rowcorr(RKX[k][1:], RKR[:-1])
    b_ = rowcorr(RKX[k][:-1], RKR[1:])
    P(f"F1 f{k:02d}: correct pairing IC={IC0[k].mean():+.4f}; wrong A (f[s+1] with r[s])={a_.mean():+.4f} (t={tstat(a_):+.2f}); wrong B (f[s-1] with r[s])={b_.mean():+.4f} "
      f"(t={tstat(b_):+.2f}); wrong A keeps {a_.mean() / IC0[k].mean():.2f}, wrong B keeps {b_.mean() / IC0[k].mean():.2f}   scout: {sc_}")
P(f"F1 largest |IC| of any feature with the return already realised on the decision day: {max(abs(rowcorr(RKX[k][1:], RKR[:-1]).mean()) for k in range(F)):.4f}   scout: 0.055 (f01)")


def fit_pred(kind, Yfit, fit_sl):
    """Least-squares fit on the days of fit_sl; returns a function giving predictions for any slice."""
    if kind == "pooled12":
        b = np.linalg.lstsq(Xc[fit_sl].reshape(-1, F), Yfit.ravel(), rcond=None)[0]
        return lambda sl: Xc[sl] @ b
    if kind == "asset_means":
        m_ = Yfit.mean(axis=0)
        return lambda sl: np.broadcast_to(m_, Xc[sl].shape[:2])
    if kind == "per_asset12":
        B = np.stack([np.linalg.lstsq(Xc[fit_sl][:, i, :], Yfit[:, i], rcond=None)[0] for i in range(N)])
        return lambda sl: np.einsum("tif,if->ti", Xc[sl], B)
    if kind in ("pooled_quadratic", "pooled_quadratic_dm", "pooled_quadratic_clip5"):
        Q = {"pooled_quadratic": Q90, "pooled_quadratic_dm": Q90_DM, "pooled_quadratic_clip5": Q90_CLIP}[kind]
        b = np.linalg.lstsq(Q[fit_sl].reshape(-1, Q.shape[2]), Yfit.ravel(), rcond=None)[0]
        return lambda sl: Q[sl] @ b
    raise ValueError(kind)


_terms = [Xc[:, :, k] for k in range(F)] + [Xc[:, :, a] * Xc[:, :, b] for a in range(F) for b in range(a, F)]
Q90 = np.stack(_terms, axis=2)                                   # 12 features, 12 squares, 66 products
Q90_DM = np.stack([dm(t_) for t_ in _terms], axis=2)             # the same, every term demeaned within the day
_Xk = np.clip(Xc, -5, 5)                                         # the scout's s09 clips every demeaned feature at +/-5 first
Q90_CLIP = np.stack([_Xk[:, :, k] for k in range(F)] + [dm(_Xk[:, :, a] * _Xk[:, :, b]) for a in range(F) for b in range(a, F)], axis=2)


ALL = slice(0, T)
H = (slice(0, 750), slice(750, 1500))
sc_f2 = {"pooled12": "0.080 / 0.077 / 0.013", "per_asset12": "0.113 / 0.041 / 0.078", "asset_means": "0.029 / 0.005 / 0.022",
         "pooled_quadratic": "0.090 / 0.073 / 0.033", "pooled_quadratic_dm": "0.090 / 0.073 / 0.033",
         "pooled_quadratic_clip5": "0.090 / 0.073 / 0.033"}
for kind in ("asset_means", "pooled12", "pooled_quadratic", "pooled_quadratic_dm", "pooled_quadratic_clip5", "per_asset12"):
    full = ic(fit_pred(kind, Y, ALL)(ALL), R).mean() if kind != "asset_means" else rowcorr(rk(fit_pred(kind, Y, ALL)(ALL)), RKR).mean()
    ins, oos = [], []
    for f_, t_ in (H, H[::-1]):
        pr = fit_pred(kind, Y[f_], f_)
        ins.append(rowcorr(rk(pr(f_)), RKR[f_]).mean())
        oos.append(rowcorr(rk(pr(t_)), RKR[t_]).mean())
    plc = {}
    for seed in (1, 2, 3):
        rng = np.random.default_rng(seed)
        vals = []
        for _ in range(20):
            Yp = np.stack([Y[t][rng.permutation(N)] for t in range(T)])
            vals.append(rowcorr(rk(fit_pred(kind, Yp, ALL)(ALL)), rk(Yp)).mean())
        plc[seed] = np.mean(vals)
    P(f"F2 {kind}: IC in-sample on all days={full:+.4f}; in-sample half={np.mean(ins):+.4f}; fitted on one half, judged on the other={np.mean(oos):+.4f}; "
      "placebo in-sample (20 permutations each, my seeds 1, 2, 3)=" + " ".join(f"{plc[s_]:+.4f}" for s_ in (1, 2, 3)) + f"   scout: {sc_f2[kind]} (placebo seed 0)")
rows = X.reshape(-1, F)
P(f"F3 distinct 12-feature rows among the 60,000 cells: {np.unique(rows, axis=0).shape[0]}; distinct daily panels: {np.unique(X.reshape(T, -1), axis=0).shape[0]}   scout: 60000 and 1500")
Zs = (rows - rows.mean(axis=0)) / rows.std(axis=0)
sq = (Zs * Zs).sum(axis=1)
Yflat = Y.ravel()
ic_in, ic_out = np.empty(T), np.empty(T)
for t in range(T):
    q = Zs[t * N:(t + 1) * N]
    d2 = sq[t * N:(t + 1) * N, None] + sq[None, :] - 2.0 * (q @ Zs.T)
    nn_in = d2.argmin(axis=1)
    d2[:, t * N:(t + 1) * N] = np.inf
    nn_out = d2.argmin(axis=1)
    ic_in[t] = stats.spearmanr(Yflat[nn_in], Y[t])[0]
    ic_out[t] = stats.spearmanr(Yflat[nn_out], Y[t])[0]
P(f"F4 1-nearest-neighbour on the 12 standardised features, ALL {T} days (no sampling, no seed): mean daily Spearman IC with the day in the fitted data={ic_in.mean():+.4f}; "
  f"with the day held out={ic_out.mean():+.4f} (se {ic_out.std(ddof=1) / np.sqrt(T):.4f})   scout: 1.000 and +0.010 on 60 random days (seed 0, se about 0.021)")
am = Y.mean(axis=0)
se_am = Y.std(axis=0, ddof=1) / np.sqrt(T)
chi_am = ((am / se_am) ** 2).sum()
a1_, a2_ = Y[:750].mean(axis=0), Y[750:].mean(axis=0)
rm = RES.mean(axis=0)
se_rm = RES.std(axis=0, ddof=1) / np.sqrt(T)
chi_rm = ((rm / se_rm) ** 2).sum()
P(f"F5 per-asset mean of the market-demeaned label: sd across assets={am.std(ddof=1):.2f} bp; chi2 against zero={chi_am:.1f} (p on 39 df={stats.chi2.sf(chi_am, 39):.3f}); "
  f"split-half Pearson={np.corrcoef(a1_, a2_)[0, 1]:+.3f}; after removing the 12-feature fit: chi2={chi_rm:.1f} (p={stats.chi2.sf(chi_rm, 39):.3f}), split-half Pearson="
  f"{np.corrcoef(RES[:750].mean(axis=0), RES[750:].mean(axis=0))[0, 1]:+.3f}   scout: +0.18 between halves; chi2 p=0.22; split-half +0.02")
null8 = [0, 2, 4, 7, 8, 9, 10, 11]
for w in range(4):
    a, b = w * 355, (w + 1) * 355
    best = max(null8, key=lambda k: abs(IC0[k][a:b].mean()))
    nxt = IC0[best][b:b + 355].mean() if b + 355 <= T else float("nan")
    P(f"F6 days {a}-{b - 1}: largest |mean IC| among the eight = {abs(IC0[best][a:b].mean()):.4f} (f{best:02d}, sign {'+' if IC0[best][a:b].mean() > 0 else '-'}); "
      f"same feature on the next 355 days: {nxt:+.4f}; f03 on this window: {IC0[3][a:b].mean():+.4f}")
P("F6   scout: 0.012 to 0.019 against 0.016 to 0.037 for f03; next window +0.016 -> +0.008, +0.012 -> -0.009, -0.019 -> +0.012; se of a 355-day mean IC 0.0085; mine: "
  f"{IC0[0].std(ddof=1) / np.sqrt(355):.4f}")

with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
    fh.write("\n".join(lines) + "\n")
