"""skeptic.source-check.r1: three sharper checks behind the verdicts on M000004, M000005, M000007.
Reads only the public dev file train.npz. Own code; nothing imported from another seat.

Regenerate (from the run directory):
  uv run --no-project --python 3.12 --with numpy --with scipy python -I groups/skeptic/seat-source-check_r1/indep/extra.py
Output: groups/skeptic/seat-source-check_r1/indep/extra.txt
"""
import os
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = ("C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/"
        "e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/fin-problem/data/public/train.npz")
OUT = os.path.join(HERE, "extra.txt")
lines = []


def P(s=""):
    lines.append(s)
    print(s, flush=True)


z = np.load(DATA, allow_pickle=False)
X = z["features"].astype(np.float64)
R = z["fwd_returns"].astype(np.float64)
T, N, F = X.shape
Y = (R - R.mean(axis=1, keepdims=True)) * 1e4
Xc = X - X.mean(axis=1, keepdims=True)
DAYM = np.repeat(np.arange(T), N).reshape(T, N)


def rk(a):
    a = np.asarray(a, dtype=float)
    less = (a[:, :, None] > a[:, None, :]).sum(axis=2)
    equal = (a[:, :, None] == a[:, None, :]).sum(axis=2)
    return less + (equal - 1) / 2.0


def rowcorr(a, b):
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    return (a * b).sum(axis=1) / np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))


def tstat(x):
    x = np.asarray(x, dtype=float)
    return x.mean() / (x.std(ddof=1) / np.sqrt(x.size))


def cl_ols(cols, y, groups):
    A = np.column_stack([c.ravel() for c in cols])
    yv = y.ravel()
    g = groups.ravel()
    XtX = A.T @ A
    beta = np.linalg.solve(XtX, A.T @ yv)
    e = yv - A @ beta
    ug, inv = np.unique(g, return_inverse=True)
    S = np.zeros((ug.size, A.shape[1]))
    np.add.at(S, inv, A * e[:, None])
    XtXi = np.linalg.inv(XtX)
    V = XtXi @ (S.T @ S) @ XtXi
    se = np.sqrt(np.diag(V))
    return beta, se, beta / se


def welch(a, b):
    return (b.mean() - a.mean()) / np.sqrt(a.var(ddof=1) / a.size + b.var(ddof=1) / b.size)


RKR = rk(R)
IC = {"f03": rowcorr(rk(X[:, :, 3]), RKR), "f07*f10": rowcorr(rk(X[:, :, 7] * X[:, :, 10]), RKR)}

# ----------------------------------------------------------------------------------------------
P("==== X1 (M000007): the scan over split days, every day against every 10th day ====")
P("t of (mean daily IC after split day d) - (mean daily IC before d), Welch, as in the message")
for nm, ic in IC.items():
    every = [(welch(ic[:d], ic[d:]), d) for d in range(250, 1251)]
    tenth = [(welch(ic[:d], ic[d:]), d) for d in range(250, 1251, 10)]
    be, bt = min(every), min(tenth)
    P(f"{nm}: every split day 250..1250 (1001 days): most negative t = {be[0]:+.2f} at split day {be[1]}")
    P(f"{nm}: every 10th split day 250, 260, ..., 1250 (101 days): most negative t = {bt[0]:+.2f} at split day {bt[1]}")
    P(f"{nm}: t at d=750: {welch(ic[:750], ic[750:]):+.2f}; at d=1000: {welch(ic[:1000], ic[1000:]):+.2f}; at d=1250: {welch(ic[:1250], ic[1250:]):+.2f}")
    n_below = sum(1 for t_, _ in every if t_ < -2.0)
    P(f"{nm}: split days (of 1001) with t below -2.0: {n_below}; first and last such day: "
      f"{min(d for t_, d in every if t_ < -2.0)} and {max(d for t_, d in every if t_ < -2.0)}")
P("scout artifact (F7 bundle, from s12): 'f03: most negative t = -2.50 at split day 1190' and 'f07*f10: most negative t = -2.92 at split day 1240',")
P("under the heading 'for every possible split day d (250..1250)'; s12_late_and_residual.py line 97 iterates range(250, 1251, 10).")

# ----------------------------------------------------------------------------------------------
P()
P("==== X2 (M000004): are the decile means monotone, and is the departure from a straight line more than noise? ====")
b12 = np.linalg.lstsq(Xc.reshape(-1, F), Y.ravel(), rcond=None)[0]
RES = Y - Xc @ b12
for k in (1, 3):
    dec = np.argsort(np.argsort(X[:, :, k], axis=1, kind="stable"), axis=1) // 4
    m = np.array([Y[dec == d].mean() for d in range(10)])
    # day-level standard errors: daily sum of the label in each decile, mean over days / 4 assets
    D = np.stack([np.where(dec == d, Y, 0.0).sum(axis=1) / 4.0 for d in range(10)], axis=1)
    se = D.std(axis=0, ddof=1) / np.sqrt(T)
    P(f"f{k:02d} decile means of the market-demeaned label (bp): " + " ".join(f"{v:+.2f}" for v in m))
    P(f"f{k:02d} standard error of each (day-level): " + " ".join(f"{v:.2f}" for v in se))
    falls = [(d + 1, d + 2, m[d + 1] - m[d], np.sqrt(se[d] ** 2 + se[d + 1] ** 2)) for d in range(9) if m[d + 1] < m[d]]
    P(f"f{k:02d} adjacent steps that go DOWN: " + "; ".join(f"decile {a}->{b}: {dlt:+.2f} bp (se of the step about {s_:.2f})" for a, b, dlt, s_ in falls))
    P(f"f{k:02d} rise from decile 2 to decile 7: {m[6] - m[1]:+.2f} bp; from decile 1 to 2: {m[1] - m[0]:+.2f}; from decile 8 to 10: {m[9] - m[7]:+.2f}")
    # departure from the pooled linear fit: decile sums of the residual label, Wald test on 9 of the 10 (they sum to zero within a day)
    Dr = np.stack([np.where(dec == d, RES, 0.0).sum(axis=1) for d in range(10)], axis=1)
    mr = Dr[:, :9].mean(axis=0)
    V = np.cov(Dr[:, :9], rowvar=False, ddof=1) / T
    chi = float(mr @ np.linalg.solve(V, mr))
    P(f"f{k:02d} decile means of the residual label after the 12-feature linear fit (bp): " + " ".join(f"{v:+.1f}" for v in Dr.mean(axis=0) / 4.0)
      + f"; Wald chi2 = {chi:.2f} on 9 df, p = {stats.chi2.sf(chi, 9):.4f}")
    # Spearman rank correlation of decile number with decile mean (1.0 = monotone)
    P(f"f{k:02d} rank correlation of decile number with decile mean: {stats.spearmanr(np.arange(10), m)[0]:+.3f} (+1.000 = monotone)")
P("scout message M000004: 'decile means of the label rise monotonically with f01 (-18.7 bp in the lowest decile, +20.1 bp in the highest) and with f03 (-7.7, +11.8)'")
P("scout artifact (F4 bundle, from s10): 'f01 (all days, se about 2.4): -18.7 -11.0 -9.8 -5.6 +1.4 +3.8 +2.7 +6.7 +10.4 +20.1'")
P("scout artifact (F4 bundle, from s10): 'f03 (all days, se about 2.4): -7.7 -1.7 -1.5 -1.4 -1.4 -2.3 -1.0 +0.4 +4.7 +11.8'")

# ----------------------------------------------------------------------------------------------
P()
P("==== X3 (M000005): does the relation of a burst day's f05 to returns last one day only? ====")
f5c = Xc[:, :, 5]
sd5 = X[:, :, 5].std(axis=1, ddof=0)
burst = np.flatnonzero(sd5 > 3)
P(f"burst days (cross-sectional sd of f05 > 3): {burst.size}")
b0 = cl_ols([f5c[burst]], Y[burst], DAYM[burst])
P(f"h=0 (the label): slope of the market-demeaned return on the burst day's f05 = {b0[0][0]:+.3f} bp per unit (se {b0[1][0]:.3f}, t={b0[2][0]:+.2f})")
rows = []
for h in range(1, 22):
    bi = burst[burst + h < T]
    bb, ss, tt = cl_ols([f5c[bi]], Y[bi + h], DAYM[bi])
    rows.append((h, bb[0], ss[0], tt[0]))
P("slope of the market-demeaned return of day t+h on f05[t], burst days t, by h (bp per unit, t clustered by burst day):")
P("  " + " ".join(f"h={h}:{b:+.2f}({t_:+.1f})" for h, b, s_, t_ in rows[:10]))
P("  " + " ".join(f"h={h}:{b:+.2f}({t_:+.1f})" for h, b, s_, t_ in rows[10:]))
for H in (1, 2, 5, 10, 21):
    bi = burst[burst + H < T]
    cum = np.stack([Y[t + 1:t + 1 + H].sum(axis=0) for t in bi])
    bb, ss, tt = cl_ols([f5c[bi]], cum, DAYM[bi])
    ics = rowcorr(rk(X[bi][:, :, 5]), rk(cum))
    P(f"cumulative market-demeaned return over t+1..t+{H} on f05[t], burst days (n={bi.size}): slope={bb[0]:+.3f} bp per unit (se {ss[0]:.3f}, t={tt[0]:+.2f}); "
      f"as a share of the h=0 slope: {bb[0] / b0[0][0]:+.2f}; mean Spearman IC={ics.mean():+.4f} (t={tstat(ics):+.2f})")
# the same for a placebo set of days: every non-burst day, f05 scaled as it is
other = np.flatnonzero(sd5 <= 3)
for H in (5, 10):
    oi = other[other + H < T]
    cum = np.stack([Y[t + 1:t + 1 + H].sum(axis=0) for t in oi])
    bb, ss, tt = cl_ols([f5c[oi]], cum, DAYM[oi])
    P(f"for comparison, other days (n={oi.size}): cumulative return over t+1..t+{H} on f05[t]: slope={bb[0]:+.3f} bp per unit (se {ss[0]:.3f}, t={tt[0]:+.2f})")
P("scout message M000005: 'The relation lasts one day: for burst days the IC with fwd_returns[t+1] is +0.016 (t=+1.0), with the sum over t+1..t+10 +0.028 (t=+1.5)'")

with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
    fh.write("\n".join(lines) + "\n")
