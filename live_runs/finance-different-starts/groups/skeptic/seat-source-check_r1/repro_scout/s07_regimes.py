"""scout.1 / s07: stability over time and regime changes in the public dev file:
feature moments by block, IC stability tests, day-level conditioning variables,
periodicity, start-of-sample effects.  Reads ONLY train.npz.

Regenerate:
  uv run --no-project --python 3.12 --with numpy --with scipy python -I <this file>
Output: out/s07_regimes.txt
"""
import os
import sys
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = ("C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/"
        "e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/fin-problem/data/public/train.npz")
OUT = os.path.join(HERE, "out", "s07_regimes.txt")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
lines = []


def P(s=""):
    lines.append(s)
    print(s)


z = np.load(DATA, allow_pickle=False)
X = z["features"].astype(np.float64)
R = z["fwd_returns"].astype(np.float64)
T, N, F = X.shape
Rx = R - R.mean(axis=1, keepdims=True)


def rowcorr(a, b):
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    return (a * b).sum(axis=1) / np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))


def ranks(a):
    return stats.rankdata(a, axis=1)


def tstat(v):
    v = np.asarray(v, dtype=float)
    return v.mean() / (v.std(ddof=1) / np.sqrt(v.size))


RR = ranks(R)
IC = np.array([rowcorr(ranks(X[:, :, k]), RR) for k in range(F)])     # [F, T]
tt = np.arange(T)

P("== s07 stability and regimes (public dev split) ==")
P()
P("-- pooled mean / sd of each feature by 250-day block (b0 = days 0-249 ... b5 = days 1250-1499) --")
for k in range(F):
    P(f"f{k:02d} mean: " + " ".join(f"{X[i * 250:(i + 1) * 250, :, k].mean():+.3f}" for i in range(6)) +
      "   sd: " + " ".join(f"{X[i * 250:(i + 1) * 250, :, k].std():.3f}" for i in range(6)))
P("returns sd:   " + " ".join(f"{R[i * 250:(i + 1) * 250].std():.5f}" for i in range(6)))
P("returns market sd: " + " ".join(f"{R[i * 250:(i + 1) * 250].mean(axis=1).std():.5f}" for i in range(6)))
P("returns mean cross-sectional sd: " + " ".join(f"{R[i * 250:(i + 1) * 250].std(axis=1).mean():.5f}" for i in range(6)))
P("returns market mean bp/day: " + " ".join(f"{R[i * 250:(i + 1) * 250].mean() * 1e4:+.2f}" for i in range(6)))

P()
P("-- start of sample: cross-sectional sd of each feature on days 0-4, 5-19, 20-59 vs days 60-1499 --")
for k in range(F):
    s = X[:, :, k].std(axis=1)
    P(f"f{k:02d}: days0-4={s[:5].mean():.3f} days5-19={s[5:20].mean():.3f} days20-59={s[20:60].mean():.3f} days60+={s[60:].mean():.3f}")
xs = R.std(axis=1)
P(f"returns xs sd: days0-4={xs[:5].mean():.5f} days5-19={xs[5:20].mean():.5f} days20-59={xs[20:60].mean():.5f} days60+={xs[60:].mean():.5f}")

P()
P("-- per-asset volatility of returns by 250-day block: is each asset's volatility constant? --")
vb = np.array([R[i * 250:(i + 1) * 250].std(axis=0) for i in range(6)])      # [6, N]
ratio = vb.max(axis=0) / vb.min(axis=0)
P(f"ratio of largest to smallest block volatility per asset: min={ratio.min():.3f} median={np.median(ratio):.3f} max={ratio.max():.3f} "
  f"(pure sampling noise with these tails gives about 1.15-1.35)")
P(f"Spearman correlation across assets of volatility in days 0-749 vs days 750-1499: {stats.spearmanr(R[:750].std(axis=0), R[750:].std(axis=0))[0]:+.4f}")
P(f"Spearman correlation across assets of mean return in days 0-749 vs days 750-1499: {stats.spearmanr(R[:750].mean(axis=0), R[750:].mean(axis=0))[0]:+.4f} "
  f"(market-demeaned: {stats.spearmanr(Rx[:750].mean(axis=0), Rx[750:].mean(axis=0))[0]:+.4f})")

P()
P("-- per-(asset, 50-day block) anomalies: largest |z| of block mean and of log block sd against all (asset, block) cells --")
for k in range(F):
    bm = np.array([X[i * 50:(i + 1) * 50, :, k].mean(axis=0) for i in range(30)])
    bs = np.log(np.array([X[i * 50:(i + 1) * 50, :, k].std(axis=0) for i in range(30)]))
    zm = (bm - bm.mean()) / bm.std()
    zs = (bs - np.median(bs)) / (1.4826 * np.median(np.abs(bs - np.median(bs))))
    P(f"f{k:02d}: max |z| of block mean={np.abs(zm).max():.2f}; max |robust z| of log block sd={np.abs(zs).max():.2f}; "
      f"smallest block sd={np.exp(bs.min()):.3f} largest={np.exp(bs.max()):.3f}")
bs = np.log(np.array([R[i * 50:(i + 1) * 50].std(axis=0) for i in range(30)]) / R.std(axis=0))
P(f"returns: log(block sd / asset sd): min={bs.min():+.3f} max={bs.max():+.3f} sd={bs.std():.3f}")

P()
P("-- stability of the daily Spearman IC with the label --")
P("feat  mean_IC  first_half  second_half  t(second-first)  trend_t   last250_vs_first1250_t   CUSUM_stat  at_day   (CUSUM 5% critical value 1.36)")
for k in range(F):
    ic = IC[k]
    a, b = ic[:750], ic[750:]
    td = (b.mean() - a.mean()) / np.sqrt(a.var(ddof=1) / a.size + b.var(ddof=1) / b.size)
    sl = stats.linregress(tt, ic)
    a2, b2 = ic[:1250], ic[1250:]
    tl = (b2.mean() - a2.mean()) / np.sqrt(a2.var(ddof=1) / a2.size + b2.var(ddof=1) / b2.size)
    cs = np.cumsum(ic - ic.mean()) / (ic.std(ddof=1) * np.sqrt(T))
    j = int(np.argmax(np.abs(cs)))
    P(f"f{k:02d} {ic.mean():+8.4f} {a.mean():+10.4f} {b.mean():+11.4f} {td:+12.2f} {sl.slope / sl.stderr:+12.2f} {tl:+14.2f} {np.abs(cs).max():18.3f} {j:8d}")

P()
P("-- rolling 125-day mean IC of the four features with a significant mean IC (window ending at the day shown) --")
P("end_day   f01      f03      f05      f06")
for e in range(125, T + 1, 125):
    P(f"{e:7d} " + " ".join(f"{IC[k][e - 125:e].mean():+.4f} " for k in (1, 3, 5, 6)))
P(f"sd of a 125-day mean IC under no change: about {0.16 / np.sqrt(125):.4f}")

P()
P("-- conditioning scan: correlation of the daily IC of feature k with a day-level state known at the close of day t --")
mk = R.mean(axis=1)
states = {}
for j in range(F):
    states[f"xsmean_f{j:02d}"] = X[:, :, j].mean(axis=1)
states["xssd_f05"] = X[:, :, 5].std(axis=1)
states["xssd_f08"] = X[:, :, 8].std(axis=1)
rm = np.r_[0.0, mk[:-1]]                                  # market return realised over day t
states["mkt_ret_today"] = rm
states["abs_mkt_ret_today"] = np.abs(rm)
rx_today = np.vstack([np.zeros((1, N)), R[:-1]])          # returns realised over day t
states["xs_disp_today"] = rx_today.std(axis=1)
for L in (21, 63):
    v = np.full(T, np.nan)
    d = np.full(T, np.nan)
    mm = np.full(T, np.nan)
    for t in range(L, T):
        v[t] = mk[t - L:t].std()
        d[t] = R[t - L:t].std(axis=1).mean()
        mm[t] = mk[t - L:t].sum()
    states[f"mkt_vol_{L}d"] = v
    states[f"xs_disp_{L}d"] = d
    states[f"mkt_ret_{L}d"] = mm
names = list(states)
P("t-statistic of corr(IC_k[t], state[t]) ; rows = state, columns = f00..f11")
allt = []
for nm in names:
    s = states[nm]
    ok = np.isfinite(s)
    row = []
    for k in range(F):
        r = np.corrcoef(IC[k][ok], s[ok])[0, 1]
        n = int(ok.sum())
        row.append(r * np.sqrt(n - 2) / np.sqrt(1 - r * r))
    allt.append(row)
    P(f"{nm:18s} " + " ".join(f"{v:+6.2f}" for v in row))
allt = np.array(allt)
skip = names.index("xssd_f05")
mask = np.ones_like(allt, bool)
mask[skip, 5] = False                      # the f05 burst effect, reported separately
P(f"cells: {mask.sum()} (excluding f05 x xssd_f05); |t|>2: {int((np.abs(allt[mask]) > 2).sum())} (expected by chance {0.0455 * mask.sum():.1f}); "
  f"|t|>3: {int((np.abs(allt[mask]) > 3).sum())} (expected {0.0027 * mask.sum():.2f}); largest |t| = {np.abs(allt[mask]).max():.2f}")

P()
P("-- f09 common component c[t] as a state: IC of f01, f03, f06 by quintile of c[t] --")
c = X[:, :, 9].mean(axis=1)
qe = np.percentile(c, [20, 40, 60, 80])
grp = np.digitize(c, qe)
P("quintile edges of c[t]: " + " ".join(f"{v:+.3f}" for v in qe))
for k in (1, 3, 6):
    P(f"f{k:02d}: " + " ".join(f"q{g + 1}={IC[k][grp == g].mean():+.4f}(t={tstat(IC[k][grp == g]):+.1f})" for g in range(5)))
comb = rowcorr(ranks(X[:, :, 3] + X[:, :, 6]), RR)
P("f03+f06: " + " ".join(f"q{g + 1}={comb[grp == g].mean():+.4f}(t={tstat(comb[grp == g]):+.1f})" for g in range(5)))
P("pooled regression of the market-demeaned label (bp) on feature and feature x c[t], day-clustered t:")
for k in (1, 3, 6):
    xk = X[:, :, k] - X[:, :, k].mean(axis=1, keepdims=True)
    A = np.stack([xk.ravel(), (xk * (c - c.mean())[:, None]).ravel()], axis=1)
    y = Rx.ravel() * 1e4
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    res = (y - A @ beta).reshape(T, N)
    G = np.zeros((2, 2))
    for j1 in range(2):
        for j2 in range(2):
            g1 = (A[:, j1].reshape(T, N) * res).sum(axis=1)
            g2 = (A[:, j2].reshape(T, N) * res).sum(axis=1)
            G[j1, j2] = (g1 * g2).sum()
    Ai = np.linalg.inv(A.T @ A)
    V = Ai @ G @ Ai
    P(f"  f{k:02d}: slope={beta[0]:+.3f} bp per unit (t={beta[0] / np.sqrt(V[0, 0]):+.2f}); interaction with c={beta[1]:+.3f} bp per unit per unit of c (t={beta[1] / np.sqrt(V[1, 1]):+.2f})")
P("c[t] 50-day block means: " + " ".join(f"{c[i * 50:(i + 1) * 50].mean():+.2f}" for i in range(30)))
P("f03 IC 50-day block means: " + " ".join(f"{IC[3][i * 50:(i + 1) * 50].mean():+.2f}" for i in range(30)))
bc = np.array([c[i * 50:(i + 1) * 50].mean() for i in range(30)])
for k in (1, 3, 6):
    bi = np.array([IC[k][i * 50:(i + 1) * 50].mean() for i in range(30)])
    r = np.corrcoef(bc, bi)[0, 1]
    P(f"correlation across the 30 blocks between block mean of c and block mean IC of f{k:02d}: {r:+.3f} (t={r * np.sqrt(28) / np.sqrt(1 - r * r):+.2f})")

P()
P("-- periodicity: mean by day_index mod 5 --")
P("market label bp: " + " ".join(f"{m}:{mk[tt % 5 == m].mean() * 1e4:+.2f}(t={tstat(mk[tt % 5 == m]):+.1f})" for m in range(5)))
P("xs sd of label: " + " ".join(f"{m}:{R.std(axis=1)[tt % 5 == m].mean():.5f}" for m in range(5)))
for k in (1, 3, 5, 6):
    P(f"IC f{k:02d}: " + " ".join(f"{m}:{IC[k][tt % 5 == m].mean():+.4f}" for m in range(5)))
P("-- periodicity: largest periodogram ordinate of the market label and of each feature's cross-sectional mean (Fisher g test) --")


def fisher_g(v):
    v = v - v.mean()
    f = np.abs(np.fft.rfft(v)) ** 2
    f = f[1:]
    g = f.max() / f.sum()
    m = f.size
    p = min(1.0, m * (1 - g) ** (m - 1))
    return g, p, T / (1 + int(np.argmax(f)))


g, p, per = fisher_g(mk)
P(f"market label: g={g:.4f} p={p:.3f} period_of_peak={per:.1f} days")
for k in (4, 5):
    g, p, per = fisher_g(X[:, :, k].mean(axis=1))
    P(f"xs mean of f{k:02d} (serially uncorrelated feature): g={g:.4f} p={p:.3f} period_of_peak={per:.1f} days")

with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
    fh.write("\n".join(lines) + "\n")
print("wrote", OUT, file=sys.stderr)
