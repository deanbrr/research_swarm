"""skeptic.source-check.r1: two context checks for M000007. Public dev file only; own code.

Regenerate (from the run directory):
  uv run --no-project --python 3.12 --with numpy --with scipy python -I groups/skeptic/seat-source-check_r1/indep/extra2.py
Output: groups/skeptic/seat-source-check_r1/indep/extra2.txt
"""
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = ("C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/"
        "e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/fin-problem/data/public/train.npz")
OUT = os.path.join(HERE, "extra2.txt")
lines = []


def P(s=""):
    lines.append(s)
    print(s, flush=True)


z = np.load(DATA, allow_pickle=False)
X = z["features"].astype(np.float64)
R = z["fwd_returns"].astype(np.float64)
T, N, F = X.shape


def rk(a):
    less = (a[:, :, None] > a[:, None, :]).sum(axis=2)
    equal = (a[:, :, None] == a[:, None, :]).sum(axis=2)
    return less + (equal - 1) / 2.0


def rowcorr(a, b):
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    return (a * b).sum(axis=1) / np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))


RKR = rk(R)
ic3 = rowcorr(rk(X[:, :, 3]), RKR)
icp = rowcorr(rk(X[:, :, 7] * X[:, :, 10]), RKR)
P("==== X4: are the two daily IC series (f03, f07*f10) independent in time, as the combined t of -3.2 assumes? ====")
P(f"time-series correlation of the two daily IC series over 1500 days: {np.corrcoef(ic3, icp)[0, 1]:+.4f} (se under independence {1 / np.sqrt(T):.4f})")
for nm, s in (("f03", ic3), ("f07*f10", icp)):
    d = s - s.mean()
    P(f"lag-1 autocorrelation of the daily IC of {nm}: {(d[1:] * d[:-1]).sum() / (d * d).sum():+.4f}")


def welch(a, b):
    return (b.mean() - a.mean()) / np.sqrt(a.var(ddof=1) / a.size + b.var(ddof=1) / b.size)


t1, t2 = welch(ic3[:1250], ic3[1250:]), welch(icp[:1250], icp[1250:])
r12 = np.corrcoef(ic3, icp)[0, 1]
P(f"t of (mean IC from day 1250) - (mean IC before): f03 {t1:+.2f}, f07*f10 {t2:+.2f}; combined as independent, (t1+t2)/sqrt(2) = {(t1 + t2) / np.sqrt(2):+.2f}; "
  f"combined allowing for the correlation r of the two series, (t1+t2)/sqrt(2(1+r)) = {(t1 + t2) / np.sqrt(2 * (1 + r12)):+.2f}")

P()
P("==== X5: how negative is the most negative split-day t when nothing changes? ====")
P("null: 1500 independent standard normal daily values; statistic: the most negative Welch t of (mean after d) - (mean before d)")
P("over every split day d = 250..1250, the scan the message describes; 20,000 simulated series, seed 20261201")
rng = np.random.default_rng(20261201)
D = np.arange(250, 1251)
nsim = 20000
mins = np.empty(nsim)
maxabs = np.empty(nsim)
mins10 = np.empty(nsim)
for b0 in range(0, nsim, 500):
    x = rng.standard_normal((500, T))
    cs = np.cumsum(x, axis=1)
    cq = np.cumsum(x * x, axis=1)
    sb, qb = cs[:, D - 1], cq[:, D - 1]
    sa, qa = cs[:, -1:] - sb, cq[:, -1:] - qb
    nb, na = D[None, :], (T - D)[None, :]
    mb, ma = sb / nb, sa / na
    vb = (qb - nb * mb * mb) / (nb - 1)
    va = (qa - na * ma * ma) / (na - 1)
    t = (ma - mb) / np.sqrt(vb / nb + va / na)
    mins[b0:b0 + 500] = t.min(axis=1)
    maxabs[b0:b0 + 500] = np.abs(t).max(axis=1)
    mins10[b0:b0 + 500] = t[:, ::10].min(axis=1)
P(f"5% and 1% points of the most negative t: {np.quantile(mins, 0.05):+.2f} and {np.quantile(mins, 0.01):+.2f}; of the largest |t|: {np.quantile(maxabs, 0.95):.2f} and {np.quantile(maxabs, 0.99):.2f}")
for nm, v in (("f03, every split day", -2.61), ("f07*f10, every split day", -2.93)):
    P(f"{nm}: observed {v:+.2f}; share of null series with a most negative t at or below it: {(mins <= v).mean():.4f}; with a largest |t| at or above {abs(v):.2f}: {(maxabs >= abs(v)).mean():.4f}")
P(f"the scan as the scout's script ran it (every 10th split day, 101 days): 5% point of the most negative t on the same null: {np.quantile(mins10, 0.05):+.2f}")
for nm, v in (("f03, every 10th split day", -2.50), ("f07*f10, every 10th split day", -2.92)):
    P(f"{nm}: observed {v:+.2f}; share of null series with a most negative t over the same 101 days at or below it: {(mins10 <= v).mean():.4f}")

with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
    fh.write("\n".join(lines) + "\n")
