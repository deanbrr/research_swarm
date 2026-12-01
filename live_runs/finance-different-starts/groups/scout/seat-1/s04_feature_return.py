"""scout.1 / s04: dependence between each feature and returns in the public dev file:
daily cross-sectional information coefficient (IC) with the label, with realised (past) returns
and with later returns; stability by sub-period.  Reads ONLY train.npz.

Regenerate:
  uv run --no-project --python 3.12 --with numpy --with scipy python -I <this file>
Output: out/s04_feature_return.txt
"""
import os
import sys
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = ("C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/"
        "e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/fin-problem/data/public/train.npz")
OUT = os.path.join(HERE, "out", "s04_feature_return.txt")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
lines = []


def P(s=""):
    lines.append(s)
    print(s)


z = np.load(DATA, allow_pickle=False)
X = z["features"].astype(np.float64)
R = z["fwd_returns"].astype(np.float64)
T, N, F = X.shape


def rowcorr(a, b):
    """Row-wise Pearson correlation of two [n, N] arrays."""
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    return (a * b).sum(axis=1) / np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))


def ranks(a):
    return stats.rankdata(a, axis=1)


def nw_se(x, L):
    """Newey-West standard error of the mean of x with L lags (Bartlett weights)."""
    x = np.asarray(x, dtype=float)
    n = x.size
    d = x - x.mean()
    s = (d * d).sum() / n
    for l in range(1, L + 1):
        s += 2 * (1 - l / (L + 1)) * (d[l:] * d[:-l]).sum() / n
    return float(np.sqrt(max(s, 1e-30) / n))


RX = [ranks(X[:, :, k]) for k in range(F)]
RR = ranks(R)

P("== s04 feature / return dependence (public dev split) ==")
P("IC[t] = cross-sectional Spearman correlation over the 40 assets between feature[t] and fwd_returns[t+h].")
P("h=0 is the label (the return the weights chosen at the close of day t earn).")
P("h=-1 is the return realised over day t (close t-1 to close t), already known at the close of day t.")
P()
P("-- h=0 (label): daily Spearman IC, 1500 days --")
P("feat   mean_IC   se_iid   t_iid   se_NW10   t_NW10   share_days_IC>0   sd_IC   lag1_autocorr_of_IC")
IC0 = np.zeros((F, T))
for k in range(F):
    ic = rowcorr(RX[k], RR)
    IC0[k] = ic
    se = ic.std(ddof=1) / np.sqrt(T)
    nse = nw_se(ic, 10)
    d = ic - ic.mean()
    ac1 = (d[1:] * d[:-1]).sum() / (d * d).sum()
    P(f"f{k:02d} {ic.mean():+9.5f} {se:8.5f} {ic.mean() / se:+7.2f} {nse:9.5f} {ic.mean() / nse:+8.2f} "
      f"{(ic > 0).mean():12.4f} {ic.std(ddof=1):11.4f} {ac1:+12.4f}")
P(f"reference: under no dependence sd_IC = 1/sqrt(N-1) = {1 / np.sqrt(N - 1):.4f}, se of the mean over 1500 days = {1 / np.sqrt(N - 1) / np.sqrt(T):.5f}")

P()
P("-- h=0 (label): daily Pearson IC on raw feature values (no ranking) --")
P("feat   mean_IC   t_iid")
for k in range(F):
    ic = rowcorr(X[:, :, k], R)
    P(f"f{k:02d} {ic.mean():+9.5f} {ic.mean() / (ic.std(ddof=1) / np.sqrt(T)):+7.2f}")

P()
P("-- h=0 (label): mean Spearman IC by third of the dev period (500 days each) and by 250-day block --")
P("feat   days0-499  days500-999  days1000-1499 |  b0     b1     b2     b3     b4     b5   (t per block in brackets)")
for k in range(F):
    ic = IC0[k]
    th = [ic[i * 500:(i + 1) * 500].mean() for i in range(3)]
    bl = [ic[i * 250:(i + 1) * 250] for i in range(6)]
    P(f"f{k:02d} {th[0]:+10.4f} {th[1]:+11.4f} {th[2]:+13.4f}  | " +
      " ".join(f"{b.mean():+.3f}({b.mean() / (b.std(ddof=1) / np.sqrt(b.size)):+.1f})" for b in bl))

P()
P("-- horizon profile: mean Spearman IC of feature[t] with fwd_returns[t+h] --")
HS = (-10, -5, -3, -2, -1, 0, 1, 2, 3, 5, 10, 21, 42)
P("feat  " + " ".join(f"h={h:+3d} " for h in HS))
for k in range(F):
    row = []
    for h in HS:
        if h >= 0:
            a, b = RX[k][:T - h], RR[h:]
        else:
            a, b = RX[k][-h:], RR[:T + h]
        row.append(rowcorr(a, b).mean())
    P(f"f{k:02d}  " + " ".join(f"{v:+.4f}" for v in row))
P(f"reference: se of each mean is about {1 / np.sqrt(N - 1) / np.sqrt(T):.4f} under no dependence")

P()
P("-- t-statistics of the same horizon profile (iid days) --")
P("feat  " + " ".join(f"h={h:+3d} " for h in HS))
for k in range(F):
    row = []
    for h in HS:
        if h >= 0:
            a, b = RX[k][:T - h], RR[h:]
        else:
            a, b = RX[k][-h:], RR[:T + h]
        ic = rowcorr(a, b)
        row.append(ic.mean() / (ic.std(ddof=1) / np.sqrt(ic.size)))
    P(f"f{k:02d}  " + " ".join(f"{v:+6.2f} " for v in row))

P()
P("-- cumulative label: mean Spearman IC of feature[t] with the SUM of fwd_returns[t .. t+H-1] --")
HC = (1, 2, 5, 10, 21)
P("feat  " + " ".join(f"H={h:>2d}    " for h in HC))
for k in range(F):
    row = []
    for H in HC:
        c = np.zeros((T - H + 1, N))
        for j in range(H):
            c += R[j:T - H + 1 + j]
        row.append(rowcorr(RX[k][:T - H + 1], ranks(c)).mean())
    P(f"f{k:02d}  " + " ".join(f"{v:+.4f} " for v in row))

P()
P("-- do features rank next-day absolute (market-demeaned) return, i.e. are they volatility proxies? --")
A = np.abs(R - R.mean(axis=1, keepdims=True))
RA = ranks(A)
for k in range(F):
    ic = rowcorr(RX[k], RA)
    ic2 = rowcorr(ranks(np.abs(X[:, :, k] - np.median(X[:, :, k], axis=1, keepdims=True))), RA)
    P(f"f{k:02d}: IC(feature, next |ret|)={ic.mean():+.5f} t={ic.mean() / (ic.std(ddof=1) / np.sqrt(T)):+.2f}; "
      f"IC(|feature - xs median|, next |ret|)={ic2.mean():+.5f} t={ic2.mean() / (ic2.std(ddof=1) / np.sqrt(T)):+.2f}")

with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
    fh.write("\n".join(lines) + "\n")
print("wrote", OUT, file=sys.stderr)
