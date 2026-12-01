"""scout.1 / s03: dependence over time of features and returns in the public dev file.
Reads ONLY train.npz.

Regenerate:
  uv run --no-project --python 3.12 --with numpy --with scipy python -I <this file>
Output: out/s03_time_dependence.txt
"""
import os
import sys
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = ("C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/"
        "e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/fin-problem/data/public/train.npz")
OUT = os.path.join(HERE, "out", "s03_time_dependence.txt")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
lines = []


def P(s=""):
    lines.append(s)
    print(s)


z = np.load(DATA, allow_pickle=False)
X = z["features"].astype(np.float64)
R = z["fwd_returns"].astype(np.float64)
T, N, F = X.shape


def acf_panel(a, lag):
    """Mean over assets of the per-asset time-series autocorrelation at `lag` (a is [T, N])."""
    out = []
    for i in range(a.shape[1]):
        v = a[:, i] - a[:, i].mean()
        out.append((v[lag:] * v[:-lag]).sum() / (v * v).sum())
    return float(np.mean(out)), float(np.std(out))


def rank_rows(a):
    return stats.rankdata(a, axis=1)


def xs_rank_autocorr(a, lag):
    """Mean over days of the Spearman correlation between the cross-sections of day t and day t+lag."""
    r = rank_rows(a)
    r = r - r.mean(axis=1, keepdims=True)
    num = (r[lag:] * r[:-lag]).sum(axis=1)
    den = np.sqrt((r[lag:] ** 2).sum(axis=1) * (r[:-lag] ** 2).sum(axis=1))
    return float((num / den).mean())


LAGS = (1, 2, 5, 10, 21, 63, 126)
P("== s03 dependence over time (public dev split) ==")
P()
P("-- features: per-asset time-series autocorrelation, mean over the 40 assets --")
P("feat " + " ".join(f"lag{l:>4d}" for l in LAGS) + "   sd_across_assets_lag1   implied_AR1_half_life_days")
for k in range(F):
    vals = [acf_panel(X[:, :, k], l) for l in LAGS]
    rho = vals[0][0]
    hl = np.log(0.5) / np.log(rho) if 0 < rho < 1 else float("nan")
    P(f"f{k:02d}  " + " ".join(f"{v[0]:+7.3f}" for v in vals) + f"   {vals[0][1]:10.3f}   {hl:14.1f}")

P()
P("-- features: autocorrelation of the cross-sectional MEAN per day (the common component) --")
P("feat " + " ".join(f"lag{l:>4d}" for l in LAGS))
for k in range(F):
    m = X[:, :, k].mean(axis=1)
    m = m - m.mean()
    P(f"f{k:02d}  " + " ".join(f"{(m[l:] * m[:-l]).sum() / (m * m).sum():+7.3f}" for l in LAGS))

P()
P("-- features: Spearman correlation between the cross-sectional ranks of day t and day t+lag (mean over days) --")
P("feat " + " ".join(f"lag{l:>4d}" for l in LAGS))
for k in range(F):
    P(f"f{k:02d}  " + " ".join(f"{xs_rank_autocorr(X[:, :, k], l):+7.3f}" for l in LAGS))

P()
P("-- features: day-to-day L1 change of the demeaned unit-gross rank vector of each feature --")
P("   v[t] = (rank - mean rank) / sum|rank - mean rank| ; stat = mean over days of sum_i |v[t,i] - v[t-1,i]|")
P("   (same construction as the incumbent's weights; 0 = identical ordering, about 1.4 = unrelated ordering)")
for k in range(F):
    r = rank_rows(X[:, :, k])
    v = r - r.mean(axis=1, keepdims=True)
    v = v / np.abs(v).sum(axis=1, keepdims=True)
    ch = np.abs(v[1:] - v[:-1]).sum(axis=1)
    P(f"f{k:02d}: mean_L1_change_per_day={ch.mean():.4f} median={np.median(ch):.4f} p05={np.percentile(ch, 5):.4f} p95={np.percentile(ch, 95):.4f}")

P()
P("-- features: same L1 change after an exponential moving average of the feature (per asset, causal) --")
P("   halflife h days: ema[t] = a*x[t] + (1-a)*ema[t-1], a = 1 - 0.5**(1/h); then rank vector as above")
HL = (2, 5, 10, 21, 42)
P("feat  raw    " + " ".join(f"hl{h:>3d}" for h in HL))
for k in range(F):
    x = X[:, :, k]
    row = []
    r = rank_rows(x)
    v = r - r.mean(axis=1, keepdims=True)
    v = v / np.abs(v).sum(axis=1, keepdims=True)
    row.append(np.abs(v[1:] - v[:-1]).sum(axis=1).mean())
    for h in HL:
        a = 1 - 0.5 ** (1.0 / h)
        e = np.empty_like(x)
        e[0] = x[0]
        for t in range(1, T):
            e[t] = a * x[t] + (1 - a) * e[t - 1]
        r = rank_rows(e)
        v = r - r.mean(axis=1, keepdims=True)
        v = v / np.abs(v).sum(axis=1, keepdims=True)
        row.append(np.abs(v[1:] - v[:-1]).sum(axis=1).mean())
    P(f"f{k:02d}  " + " ".join(f"{c:5.3f}" for c in row))

P()
P("-- returns: autocorrelation --")
RL = (1, 2, 3, 4, 5, 10, 21)
band = 1.96 / np.sqrt(T)
P(f"white-noise 95% band for one series of {T} days: +/-{band:.4f}; for the mean over 40 independent series: +/-{band / np.sqrt(N):.4f}")
m = R.mean(axis=1)
mm = m - m.mean()
P("equal-weight market return ACF:        " + " ".join(f"lag{l}={(mm[l:] * mm[:-l]).sum() / (mm * mm).sum():+.4f}" for l in RL))
P("raw asset returns, mean ACF over assets: " + " ".join(f"lag{l}={acf_panel(R, l)[0]:+.4f}" for l in RL))
Rx = R - R.mean(axis=1, keepdims=True)
P("market-demeaned asset returns, mean ACF: " + " ".join(f"lag{l}={acf_panel(Rx, l)[0]:+.4f}" for l in RL))
P("abs market-demeaned returns, mean ACF:   " + " ".join(f"lag{l}={acf_panel(np.abs(Rx), l)[0]:+.4f}" for l in RL))
am = np.abs(mm)
am = am - am.mean()
P("abs market return ACF:                   " + " ".join(f"lag{l}={(am[l:] * am[:-l]).sum() / (am * am).sum():+.4f}" for l in RL))
xs = R.std(axis=1)
xs = xs - xs.mean()
P("cross-sectional dispersion ACF:          " + " ".join(f"lag{l}={(xs[l:] * xs[:-l]).sum() / (xs * xs).sum():+.4f}" for l in RL))

P()
P("-- returns: does the past return of an asset rank the next day's return across assets? --")
P("   signal[t] = sum of the last k realised daily returns (through the close of day t); label = fwd_returns[t]")
P("   daily cross-sectional Spearman IC; mean, standard error (iid days), t")
for kwin in (1, 2, 5, 10, 21, 63, 126, 252):
    ics = []
    for t in range(kwin, T):
        sig = R[t - kwin:t].sum(axis=0)          # returns realised up to the close of day t
        ics.append(stats.spearmanr(sig, R[t])[0])
    ics = np.array(ics)
    P(f"past {kwin:3d}-day return: mean_IC={ics.mean():+.5f} se={ics.std(ddof=1) / np.sqrt(ics.size):.5f} "
      f"t={ics.mean() / (ics.std(ddof=1) / np.sqrt(ics.size)):+.2f} n_days={ics.size}")

P()
P("-- returns: does past realised volatility rank next-day return or next-day |return|? --")
for kwin in (21, 63):
    ic1, ic2 = [], []
    for t in range(kwin, T):
        sig = R[t - kwin:t].std(axis=0)
        ic1.append(stats.spearmanr(sig, R[t])[0])
        ic2.append(stats.spearmanr(sig, np.abs(R[t] - R[t].mean()))[0])
    ic1 = np.array(ic1)
    ic2 = np.array(ic2)
    P(f"past {kwin}-day vol vs next return: mean_IC={ic1.mean():+.5f} t={ic1.mean() / (ic1.std(ddof=1) / np.sqrt(ic1.size)):+.2f}; "
      f"vs next |demeaned return|: mean_IC={ic2.mean():+.5f} t={ic2.mean() / (ic2.std(ddof=1) / np.sqrt(ic2.size)):+.2f}")

with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
    fh.write("\n".join(lines) + "\n")
print("wrote", OUT, file=sys.stderr)
