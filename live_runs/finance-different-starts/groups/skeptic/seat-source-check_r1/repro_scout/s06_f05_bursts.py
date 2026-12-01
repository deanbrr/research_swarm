"""scout.1 / s06: the "burst days" of feature f05 in the public dev file: when they occur,
what f05 looks like on them, what the label looks like on them, and how long the relation lasts.
Reads ONLY train.npz.

Regenerate:
  uv run --no-project --python 3.12 --with numpy --with scipy python -I <this file>
Output: out/s06_f05_bursts.txt
"""
import os
import sys
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = ("C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/"
        "e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/fin-problem/data/public/train.npz")
OUT = os.path.join(HERE, "out", "s06_f05_bursts.txt")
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
x5 = X[:, :, 5]


def rowcorr(a, b):
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    return (a * b).sum(axis=1) / np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))


def ranks(a):
    return stats.rankdata(a, axis=1)


def tstat(v):
    v = np.asarray(v, dtype=float)
    return v.mean() / (v.std(ddof=1) / np.sqrt(v.size))


sd5 = x5.std(axis=1)
P("== s06 burst days of f05 (public dev split) ==")
P()
P("-- the cross-sectional sd of f05 per day is bimodal --")
edges = [0, 0.6, 0.8, 1.0, 1.2, 1.5, 2, 3, 4, 6, 8, 10, 12, 14]
h, _ = np.histogram(sd5, bins=edges)
P("histogram of the daily cross-sectional sd of f05: " + " ".join(f"[{a},{b}):{c}" for a, b, c in zip(edges[:-1], edges[1:], h)))
burst = sd5 > 3
nb = int(burst.sum())
P(f"burst day := cross-sectional sd of f05 > 3. burst days: {nb} of {T} ({nb / T:.4f}); largest sd on a non-burst day: {sd5[~burst].max():.3f}; smallest sd on a burst day: {sd5[burst].min():.3f}")
P(f"sd of f05 on burst days: mean={sd5[burst].mean():.3f} min={sd5[burst].min():.3f} median={np.median(sd5[burst]):.3f} max={sd5[burst].max():.3f}")
P(f"sd of f05 on other days: mean={sd5[~burst].mean():.3f} min={sd5[~burst].min():.3f} median={np.median(sd5[~burst]):.3f} max={sd5[~burst].max():.3f}")
xb = x5[burst] / sd5[burst][:, None]
xn = x5[~burst] / sd5[~burst][:, None]
P(f"shape within the day after dividing by the day's sd: burst days excess kurtosis={stats.kurtosis(xb.ravel()):+.3f} skew={stats.skew(xb.ravel()):+.3f}; "
  f"other days excess kurtosis={stats.kurtosis(xn.ravel()):+.3f} skew={stats.skew(xn.ravel()):+.3f}")
P(f"share of all f05 cells with |value| > 3 that fall on burst days: {(np.abs(x5[burst]) > 3).sum() / (np.abs(x5) > 3).sum():.4f}")
P(f"share of the total sum of squares of f05 that falls on burst days: {(x5[burst] ** 2).sum() / (x5 ** 2).sum():.4f}")

P()
P("-- when do burst days occur? --")
idx = np.where(burst)[0]
P("burst day indices: " + " ".join(str(i) for i in idx))
gaps = np.diff(idx)
P(f"gaps between consecutive burst days: mean={gaps.mean():.2f} median={np.median(gaps):.1f} min={gaps.min()} max={gaps.max()} "
  f"(geometric with p={nb / T:.4f} has mean {T / nb:.2f}, median {np.log(0.5) / np.log(1 - nb / T):.1f})")
P(f"consecutive burst days (gap = 1): {int((gaps == 1).sum())} pairs; expected if independent: {nb * nb / T:.2f}")
P("burst days per 250-day block: " + " ".join(str(int(burst[i * 250:(i + 1) * 250].sum())) for i in range(6)))
b = burst.astype(float)
bd = b - b.mean()
P("autocorrelation of the burst indicator: " + " ".join(f"lag{l}={(bd[l:] * bd[:-l]).sum() / (bd * bd).sum():+.4f}" for l in (1, 2, 3, 5, 10, 21)) + f" (95% band +/-{1.96 / np.sqrt(T):.4f})")
P("burst days by day_index mod 5:  " + " ".join(f"{m}:{int(burst[np.arange(T) % 5 == m].sum())}" for m in range(5)))
P("burst days by day_index mod 21: " + " ".join(f"{m}:{int(burst[np.arange(T) % 21 == m].sum())}" for m in range(21)))

P()
P("-- can a burst day be anticipated from the day before? (values on day t-1 before burst day t vs before other days) --")
prev_sd5 = sd5[:-1]
nxt_burst = burst[1:]
P(f"sd of f05 on the previous day: before a burst day mean={prev_sd5[nxt_burst].mean():.3f}; before other days mean={prev_sd5[~nxt_burst].mean():.3f}")
mk = R.mean(axis=1)
xsd = R.std(axis=1)
# market return realised over day t-1 -> t is fwd_returns[t-1]; known at close t
P(f"|market return| realised on the day before: before burst mean={np.abs(mk[:-1])[nxt_burst].mean():.5f}; before other days mean={np.abs(mk[:-1])[~nxt_burst].mean():.5f}")
c9 = X[:, :, 9].mean(axis=1)
P(f"f09 common component on the previous day: before burst mean={c9[:-1][nxt_burst].mean():+.4f}; before other days mean={c9[:-1][~nxt_burst].mean():+.4f} (sd of c = {c9.std():.3f})")
P("day-level means of the other features on burst days vs other days (cross-sectional mean and sd):")
for k in range(F):
    m = X[:, :, k].mean(axis=1)
    s = X[:, :, k].std(axis=1)
    tm = (m[burst].mean() - m[~burst].mean()) / np.sqrt(m[burst].var(ddof=1) / nb + m[~burst].var(ddof=1) / (T - nb))
    ts = (s[burst].mean() - s[~burst].mean()) / np.sqrt(s[burst].var(ddof=1) / nb + s[~burst].var(ddof=1) / (T - nb))
    P(f"  f{k:02d}: xs mean burst={m[burst].mean():+.4f} other={m[~burst].mean():+.4f} t={tm:+.2f}; xs sd burst={s[burst].mean():.4f} other={s[~burst].mean():.4f} t={ts:+.2f}")

P()
P("-- the label on burst days --")
P(f"cross-sectional sd of the label: burst days mean={xsd[burst].mean():.5f}; other days mean={xsd[~burst].mean():.5f}; "
  f"t={(xsd[burst].mean() - xsd[~burst].mean()) / np.sqrt(xsd[burst].var(ddof=1) / nb + xsd[~burst].var(ddof=1) / (T - nb)):+.2f}")
P(f"market (equal-weight) label: burst days mean_bp={mk[burst].mean() * 1e4:+.2f} sd={mk[burst].std():.5f}; other days mean_bp={mk[~burst].mean() * 1e4:+.2f} sd={mk[~burst].std():.5f}")
# realised return on the burst day itself = fwd_returns[t-1]
bi = idx[idx >= 1]
oi = np.where(~burst)[0]
oi = oi[oi >= 1]
P(f"cross-sectional sd of the return realised ON the day (fwd_returns[t-1]): burst days mean={xsd[bi - 1].mean():.5f}; other days mean={xsd[oi - 1].mean():.5f}")

P()
P("-- how the label relates to f05 on burst days and on other days --")
ic = rowcorr(ranks(x5), ranks(R))
icp = rowcorr(x5, R)
P(f"Spearman IC with the label: burst days mean={ic[burst].mean():+.4f} sd={ic[burst].std(ddof=1):.4f} t={tstat(ic[burst]):+.2f} share>0={(ic[burst] > 0).mean():.3f} min={ic[burst].min():+.3f}")
P(f"Spearman IC with the label: other days mean={ic[~burst].mean():+.4f} sd={ic[~burst].std(ddof=1):.4f} t={tstat(ic[~burst]):+.2f} share>0={(ic[~burst] > 0).mean():.3f}")
P(f"Pearson IC with the label:  burst days mean={icp[burst].mean():+.4f} t={tstat(icp[burst]):+.2f}; other days mean={icp[~burst].mean():+.4f} t={tstat(icp[~burst]):+.2f}")
for name, m in (("burst days", burst), ("other days", ~burst)):
    xv = (x5[m] - x5[m].mean(axis=1, keepdims=True)).ravel()
    yv = Rx[m].ravel() * 1e4
    bb = (xv * yv).sum() / (xv * xv).sum()
    # day-clustered standard error
    num = ((x5[m] - x5[m].mean(axis=1, keepdims=True)) * (Rx[m] * 1e4 - bb * (x5[m] - x5[m].mean(axis=1, keepdims=True)))).sum(axis=1)
    se = np.sqrt((num ** 2).sum()) / (xv * xv).sum()
    r2 = 1 - ((yv - bb * xv) ** 2).sum() / (yv ** 2).sum()
    P(f"pooled slope of the market-demeaned label on f05, {name}: {bb:+.3f} bp per unit (day-clustered se {se:.3f}, t={bb / se:+.2f}); R2={r2:.5f}; "
      f"sd of fitted part={np.abs(bb) * xv.std():.2f} bp vs sd of label={yv.std():.2f} bp")
P("slope by sub-period on burst days (bp per unit): " + " ".join(
    f"days{a}-{b - 1}:{((x5[a:b][burst[a:b]] - x5[a:b][burst[a:b]].mean(axis=1, keepdims=True)) * Rx[a:b][burst[a:b]]).sum() / ((x5[a:b][burst[a:b]] - x5[a:b][burst[a:b]].mean(axis=1, keepdims=True)) ** 2).sum() * 1e4:+.2f}(n={int(burst[a:b].sum())})"
    for a, b in ((0, 500), (500, 1000), (1000, 1500))))
P("Spearman IC on burst days by sub-period: " + " ".join(
    f"days{a}-{b - 1}:{ic[a:b][burst[a:b]].mean():+.4f}(n={int(burst[a:b].sum())})" for a, b in ((0, 500), (500, 1000), (1000, 1500))))

P()
P("-- horizon: Spearman IC of f05[t] with fwd_returns[t+h], for burst days t and for other days t --")
RR = ranks(R)
R5 = ranks(x5)
P("h      burst_mean   burst_t   other_mean   other_t")
for hh in (-5, -3, -2, -1, 0, 1, 2, 3, 5, 10):
    tt = np.arange(T)
    ok = (tt + hh >= 0) & (tt + hh < T)
    t_b = tt[ok & burst]
    t_o = tt[ok & ~burst]
    icb = rowcorr(R5[t_b], RR[t_b + hh])
    ico = rowcorr(R5[t_o], RR[t_o + hh])
    P(f"h={hh:+3d} {icb.mean():+11.4f} {tstat(icb):+9.2f} {ico.mean():+12.4f} {tstat(ico):+9.2f}")

P("-- after the first day: Spearman IC of f05[t] on burst days t with the SUM of fwd_returns[t+1 .. t+H] (the label itself, h=0, excluded) --")
row = []
for H in (1, 2, 5, 10, 21):
    t_b = idx[idx + H < T]
    cum = np.zeros((t_b.size, N))
    for j in range(1, H + 1):
        cum += R[t_b + j]
    icb = rowcorr(R5[t_b], ranks(cum))
    row.append(f"H={H}:{icb.mean():+.4f}(t={tstat(icb):+.2f},n={t_b.size})")
P(" ".join(row))
P("-- the day before: Spearman IC of f05[t] on burst days t with the return realised over day t (fwd_returns[t-1]) and over the 5 days up to t --")
t_b = idx[idx >= 5]
ic1 = rowcorr(R5[t_b], RR[t_b - 1])
cum = np.zeros((t_b.size, N))
for j in range(1, 6):
    cum += R[t_b - j]
ic5 = rowcorr(R5[t_b], ranks(cum))
P(f"realised over day t: {ic1.mean():+.4f} (t={tstat(ic1):+.2f}); over the 5 days up to t: {ic5.mean():+.4f} (t={tstat(ic5):+.2f})")

P()
P("-- the other features on burst days: Spearman IC with the label --")
P("feat   burst_mean(t)       other_mean(t)")
for k in range(F):
    i2 = rowcorr(ranks(X[:, :, k]), RR)
    P(f"f{k:02d} {i2[burst].mean():+.4f}({tstat(i2[burst]):+5.2f}) {i2[~burst].mean():+.4f}({tstat(i2[~burst]):+5.2f})")

P()
P("-- how much of f05's total cross-sectional covariance with the label is earned on burst days --")
xc = x5 - x5.mean(axis=1, keepdims=True)
cov = (xc * Rx).sum(axis=1)
P(f"sum over days of sum_i f05c[t,i]*label[t,i]: burst days share = {cov[burst].sum() / cov.sum():.4f} of the total, from {nb / T:.4f} of the days")
P(f"sum over days of the daily Spearman IC of f05: burst days share = {ic[burst].sum() / ic.sum():.4f} of the total, from {nb / T:.4f} of the days")

with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
    fh.write("\n".join(lines) + "\n")
print("wrote", OUT, file=sys.stderr)
