"""scout.1 / s02: distributions, scales, tails, quantisation and variance decomposition
of the 12 features and of the returns in the public dev file.  Reads ONLY train.npz.

Regenerate:
  uv run --no-project --python 3.12 --with numpy --with scipy python -I <this file>
Output: out/s02_distributions.txt
"""
import os
import sys
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = ("C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/"
        "e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/fin-problem/data/public/train.npz")
OUT = os.path.join(HERE, "out", "s02_distributions.txt")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
lines = []


def P(s=""):
    lines.append(s)
    print(s)


z = np.load(DATA, allow_pickle=False)
X = z["features"].astype(np.float64)
R = z["fwd_returns"].astype(np.float64)
X32 = z["features"]
T, N, F = X.shape

P("== s02 distributions (public dev split, T=1500, N=40) ==")
P()
P("-- pooled distribution of each feature (60000 cells) --")
P("feat      mean      std       min       p01       p50       p99       max     skew  exkurt")
for k in range(F):
    v = X[:, :, k].ravel()
    q = np.percentile(v, [1, 50, 99])
    P(f"f{k:02d} {v.mean():+9.4f} {v.std():9.4f} {v.min():+9.4f} {q[0]:+9.4f} {q[1]:+9.4f} "
      f"{q[2]:+9.4f} {v.max():+9.4f} {stats.skew(v):+8.3f} {stats.kurtosis(v):+8.2f}")

P()
P("-- tails: cells further than k robust sigmas (1.4826*MAD) from the pooled median --")
P("feat   robust_sigma   n>5sig   n>8sig  n>12sig   largest_abs_robust_z")
for k in range(F):
    v = X[:, :, k].ravel()
    med = np.median(v)
    rs = 1.4826 * np.median(np.abs(v - med))
    rz = np.abs(v - med) / rs
    P(f"f{k:02d} {rs:14.5f} {int((rz > 5).sum()):8d} {int((rz > 8).sum()):8d} {int((rz > 12).sum()):8d} {rz.max():12.2f}")

P()
P("-- quantisation: smallest positive gap between sorted distinct float32 values and decimals test --")
for k in range(F):
    v = X32[:, :, k].ravel()
    u = np.unique(v)
    gaps = np.diff(u.astype(np.float64))
    res = {}
    for dec in (1, 2, 3, 4, 5):
        res[dec] = bool(np.all(np.round(v.astype(np.float64), dec).astype(np.float32) == v))
    first = next((dec for dec in (1, 2, 3, 4, 5) if res[dec]), None)
    P(f"f{k:02d}: distinct={u.size} min_gap={gaps.min():.6f} median_gap={np.median(gaps):.6f} "
      f"all_values_are_multiples_of_10^-d_for_smallest_d={first}")

P()
P("-- variance decomposition of each feature: share of pooled variance explained by --")
P("   asset fixed effect (time-mean per asset), day fixed effect (cross-sectional mean per day), residual")
P("feat   asset_FE   day_FE   residual")
for k in range(F):
    x = X[:, :, k]
    g = x.mean()
    a = x.mean(axis=0, keepdims=True) - g
    dfe = x.mean(axis=1, keepdims=True) - g
    res = x - g - a - dfe
    tot = ((x - g) ** 2).sum()
    P(f"f{k:02d} {(a ** 2).sum() * T / tot:9.4f} {(dfe ** 2).sum() * N / tot:8.4f} {(res ** 2).sum() / tot:9.4f}")

P()
P("-- per-day cross-section: is each feature standardised across assets within the day? --")
P("feat   mean_of_xs_mean  sd_of_xs_mean  mean_of_xs_std  sd_of_xs_std  min_xs_std  max_xs_std")
for k in range(F):
    m = X[:, :, k].mean(axis=1)
    s = X[:, :, k].std(axis=1)
    P(f"f{k:02d} {m.mean():+15.4f} {m.std():14.4f} {s.mean():15.4f} {s.std():13.4f} {s.min():11.4f} {s.max():11.4f}")

P()
P("-- per-asset time-mean and time-std of each feature: spread across the 40 assets --")
P("feat   min_asset_mean  max_asset_mean  min_asset_std  max_asset_std")
for k in range(F):
    m = X[:, :, k].mean(axis=0)
    s = X[:, :, k].std(axis=0)
    P(f"f{k:02d} {m.min():+14.4f} {m.max():+15.4f} {s.min():14.4f} {s.max():14.4f}")

P()
P("-- returns: pooled distribution --")
v = R.ravel()
q = np.percentile(v, [0.1, 1, 50, 99, 99.9])
P(f"mean={v.mean():+.6f} std={v.std():.6f} min={v.min():+.6f} p0.1={q[0]:+.6f} p1={q[1]:+.6f} "
  f"p50={q[2]:+.6f} p99={q[3]:+.6f} p99.9={q[4]:+.6f} max={v.max():+.6f}")
P(f"skew={stats.skew(v):+.4f} excess_kurtosis={stats.kurtosis(v):+.4f}")
sd = v.std()
for kk in (3, 4, 5, 6, 8):
    n = int((np.abs(v - v.mean()) > kk * sd).sum())
    exp = 2 * stats.norm.sf(kk) * v.size
    P(f"|return - mean| > {kk} pooled sd: observed={n} expected_if_normal={exp:.2f}")
P(f"annualised pooled volatility = {sd * np.sqrt(252):.4f}; mean daily return in bp = {v.mean() * 1e4:+.3f}")

P()
P("-- returns: per-asset mean (bp/day), volatility (daily), skew, excess kurtosis --")
P("asset  mean_bp   t_mean   daily_vol    skew  exkurt      min      max")
for i in range(N):
    r = R[:, i]
    P(f"A{i:02d} {r.mean() * 1e4:+8.3f} {r.mean() / r.std(ddof=1) * np.sqrt(T):+8.2f} {r.std():11.5f} "
      f"{stats.skew(r):+7.3f} {stats.kurtosis(r):+7.2f} {r.min():+8.4f} {r.max():+8.4f}")
vol = R.std(axis=0)
mu = R.mean(axis=0)
P(f"per-asset daily vol: min={vol.min():.5f} median={np.median(vol):.5f} max={vol.max():.5f} ratio_max_min={vol.max() / vol.min():.2f}")
P(f"per-asset mean return bp/day: min={mu.min() * 1e4:+.3f} median={np.median(mu) * 1e4:+.3f} max={mu.max() * 1e4:+.3f} "
  f"cross-asset sd={mu.std() * 1e4:.3f}; sampling sd expected from noise alone={np.mean(vol) / np.sqrt(T) * 1e4:.3f}")

P()
P("-- returns: per-day cross-section --")
xm = R.mean(axis=1)
xs = R.std(axis=1)
P(f"equal-weight (market) daily return: mean_bp={xm.mean() * 1e4:+.3f} sd={xm.std():.5f} skew={stats.skew(xm):+.3f} exkurt={stats.kurtosis(xm):+.2f}")
P(f"cross-sectional sd of returns per day: mean={xs.mean():.5f} sd={xs.std():.5f} min={xs.min():.5f} max={xs.max():.5f}")
P(f"share of pooled return variance that is the day fixed effect (market) = {N * ((xm - v.mean()) ** 2).sum() / ((v - v.mean()) ** 2).sum():.4f}")
P(f"share of pooled return variance that is the asset fixed effect (mean return) = {T * ((mu - v.mean()) ** 2).sum() / ((v - v.mean()) ** 2).sum():.5f}")

with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
    fh.write("\n".join(lines) + "\n")
print("wrote", OUT, file=sys.stderr)
