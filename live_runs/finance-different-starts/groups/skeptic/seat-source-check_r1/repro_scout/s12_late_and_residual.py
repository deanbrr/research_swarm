"""scout.1 / s12: (1) is the feature/label relation weaker at the end of the dev period, and is
that tied to time or to the level of f09's common component; (2) do past returns rank the label
once the features' own effects are removed; (3) joint test of scaling with asset volatility.
Dependence is measured as daily cross-sectional IC or regression slopes in bp; no trading rule is
scored.  Reads ONLY train.npz.

Regenerate:
  uv run --no-project --python 3.12 --with numpy --with scipy python -I <this file>
Output: out/s12_late_and_residual.txt
"""
import os
import sys
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = ("C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/"
        "e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/fin-problem/data/public/train.npz")
OUT = os.path.join(HERE, "out", "s12_late_and_residual.txt")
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
Xc = X - X.mean(axis=1, keepdims=True)
lab = Rx * 1e4
burst = X[:, :, 5].std(axis=1) > 3
c9 = X[:, :, 9].mean(axis=1)
cz = (c9 - c9.mean()) / c9.std()
prod = X[:, :, 7] * X[:, :, 10]
pc = prod - prod.mean(axis=1, keepdims=True)


def rowcorr(a, b):
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    return (a * b).sum(axis=1) / np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))


def ranks(a):
    return stats.rankdata(a, axis=1)


def tstat(v):
    v = np.asarray(v, dtype=float)
    return v.mean() / (v.std(ddof=1) / np.sqrt(v.size))


def tdiff(a, b):
    return (b.mean() - a.mean()) / np.sqrt(a.var(ddof=1) / a.size + b.var(ddof=1) / b.size)


def clustered(Acols, y):
    A = np.stack([c.ravel() for c in Acols], axis=1)
    b = np.linalg.solve(A.T @ A, A.T @ y.ravel())
    res = (y.ravel() - A @ b).reshape(y.shape)
    S = np.stack([(c * res).sum(axis=1) for c in Acols], axis=1)
    Ai = np.linalg.inv(A.T @ A)
    V = Ai @ (S.T @ S) @ Ai
    return b, b / np.sqrt(np.diag(V)), res


RR = ranks(R)
sig = {
    "f01": rowcorr(ranks(X[:, :, 1]), RR),
    "f03": rowcorr(ranks(X[:, :, 3]), RR),
    "f05": rowcorr(ranks(X[:, :, 5]), RR),
    "f07*f10": rowcorr(ranks(prod), RR),
}
P("== s12 end-of-period weakening, residual momentum, volatility scaling (public dev split) ==")
P()
P("-- (1a) mean daily IC in days 0-1249 against days 1250-1499 (the 250 days next to the held-out data) --")
P("signal     days0-1249   days1250-1499   t_of_difference   CUSUM_stat   CUSUM_at_day")
tt = np.arange(T)
zs = []
for nm, ic in sig.items():
    a, b = ic[:1250], ic[1250:]
    cs = np.cumsum(ic - ic.mean()) / (ic.std(ddof=1) * np.sqrt(T))
    td = tdiff(a, b)
    zs.append(td)
    P(f"{nm:8s} {a.mean():+11.4f} {b.mean():+14.4f} {td:+15.2f} {np.abs(cs).max():13.3f} {int(np.argmax(np.abs(cs))):12d}")
P(f"f03 and f07*f10 are cross-sectionally uncorrelated (mean daily correlation {rowcorr(X[:, :, 3], prod).mean():+.4f}); "
  f"their two t-values combined: {(zs[1] + zs[3]) / np.sqrt(2):+.2f}")
P("caution: the window 1250-1499 was chosen after looking at the 250-day blocks; for every possible split day d (250..1250),")
P("t of (mean IC after d) - (mean IC before d):")
for nm in ("f03", "f07*f10"):
    ic = sig[nm]
    best = min(((tdiff(ic[:d], ic[d:]), d) for d in range(250, 1251, 10)), key=lambda q: q[0])
    P(f"  {nm}: most negative t = {best[0]:+.2f} at split day {best[1]}; t at d=750: {tdiff(ic[:750], ic[750:]):+.2f}; at d=1000: {tdiff(ic[:1000], ic[1000:]):+.2f}; at d=1250: {tdiff(ic[:1250], ic[1250:]):+.2f}")
P("pooled slope of the market-demeaned label on each signal alone (bp per unit, day-clustered t), by period:")
for nm, xx in (("f01", Xc[:, :, 1]), ("f03", Xc[:, :, 3]), ("f05", Xc[:, :, 5]), ("f07*f10", pc)):
    row = []
    for a, bq in ((0, 1250), (1250, 1500)):
        bb, tq, _ = clustered([xx[a:bq]], lab[a:bq])
        row.append(f"days {a}-{bq - 1}: {bb[0]:+.3f} (t={tq[0]:+.2f})")
    P(f"  {nm:8s} " + " | ".join(row))
comb = (sig["f03"] + sig["f07*f10"]) / 2
P("mean of the two daily ICs (f03, f07*f10) by 125-day window: " + " ".join(f"{comb[e - 125:e].mean():+.3f}" for e in range(125, T + 1, 125)))
P("f09 common component c[t], mean by the same 125-day windows:   " + " ".join(f"{c9[e - 125:e].mean():+.2f}" for e in range(125, T + 1, 125)))

P()
P("-- (1b) time or state? mean daily IC by period (before / from day 1250) and by level of c[t] (at or below / above its 80th percentile) --")
hi = c9 > np.percentile(c9, 80)
late = tt >= 1250
P(f"days in each cell: early&c_low={int((~late & ~hi).sum())} early&c_high={int((~late & hi).sum())} late&c_low={int((late & ~hi).sum())} late&c_high={int((late & hi).sum())}")
for nm, ic in sig.items():
    cells = [ic[~late & ~hi], ic[~late & hi], ic[late & ~hi], ic[late & hi]]
    P(f"{nm:8s} early&c_low={cells[0].mean():+.4f}(t={tstat(cells[0]):+.1f}) early&c_high={cells[1].mean():+.4f}(t={tstat(cells[1]):+.1f}) "
      f"late&c_low={cells[2].mean():+.4f}(t={tstat(cells[2]):+.1f}) late&c_high={cells[3].mean():+.4f}(t={tstat(cells[3]):+.1f})")
P("regression of the daily IC on a constant, the late dummy and the c_high dummy (t):")
for nm, ic in sig.items():
    A = np.stack([np.ones(T), late.astype(float), hi.astype(float)], axis=1)
    b = np.linalg.solve(A.T @ A, A.T @ ic)
    res = ic - A @ b
    V = np.linalg.inv(A.T @ A) * (res @ res) / (T - 3)
    P(f"  {nm:8s} const={b[0]:+.4f} late={b[1]:+.4f}(t={b[1] / np.sqrt(V[1, 1]):+.2f}) c_high={b[2]:+.4f}(t={b[2] / np.sqrt(V[2, 2]):+.2f})")
P("IC of f07*f10 by quintile of c[t]: " + " ".join(
    f"q{g + 1}={sig['f07*f10'][np.digitize(c9, np.percentile(c9, [20, 40, 60, 80])) == g].mean():+.4f}" for g in range(5)))
b, t, _ = clustered([pc, pc * cz[:, None]], lab)
P(f"pooled regression of the label on f07*f10 and (f07*f10) x c: slope={b[0]:+.3f} (t={t[0]:+.2f}); interaction={b[1]:+.3f} (t={t[1]:+.2f})")

P()
P("-- (2) past returns after the features are accounted for --")
cols = [Xc[:, :, 1], Xc[:, :, 3], Xc[:, :, 5], pc]
b, t, res = clustered(cols, lab)
P("fitted model for the label (bp): " + " ".join(f"{nm}:{bb:+.3f}(t={tq:+.1f})" for nm, bb, tq in zip(("f01", "f03", "f05", "f07*f10"), b, t)))
fit = lab - res
P(f"sd of the fitted part={fit.std():.2f} bp; sd of the residual={res.std():.2f} bp")
P("signal[t] = sum of the last k realised market-demeaned returns of the asset (known at the close of day t)")
P("k     IC_with_label(t)       IC_with_fitted_part(t)   IC_with_residual_label(t)")
for k in (1, 2, 5, 10, 21, 63):
    s = np.zeros((T - k, N))
    for j in range(k):
        s += Rx[j:T - k + j]
    # s[i] uses returns rows i..i+k-1, known at the close of day i+k; label row i+k
    i1 = rowcorr(ranks(s), RR[k:])
    i2 = rowcorr(ranks(s), ranks(fit[k:]))
    i3 = rowcorr(ranks(s), ranks(res[k:]))
    P(f"{k:3d} {i1.mean():+10.5f}({tstat(i1):+5.2f}) {i2.mean():+14.5f}({tstat(i2):+6.2f}) {i3.mean():+16.5f}({tstat(i3):+5.2f})")
P("the same with past RESIDUAL returns (label minus fitted part, which a candidate could rebuild from the history it is given):")
for k in (1, 2, 5, 10, 21, 63):
    s = np.zeros((T - k, N))
    for j in range(k):
        s += res[j:T - k + j]
    i3 = rowcorr(ranks(s), ranks(res[k:]))
    P(f"{k:3d} IC_with_residual_label={i3.mean():+.5f} (t={tstat(i3):+.2f})")
ac = [np.mean([np.corrcoef(res[l:, i], res[:-l, i])[0, 1] for i in range(N)]) for l in (1, 2, 3, 5, 10)]
P("mean over assets of the autocorrelation of the residual label: " + " ".join(f"lag{l}={a:+.4f}" for l, a in zip((1, 2, 3, 5, 10), ac)) + f" (band for the mean about +/-{1.96 / np.sqrt(T * N):.4f})")

P()
P("-- (3) joint test of scaling with asset volatility --")
m = R.mean(axis=1)
beta = np.array([np.cov(R[:, i], m)[0, 1] / m.var(ddof=1) for i in range(N)])
ivol = (R - np.outer(m, beta)).std(axis=0)
v = ivol / ivol.mean()
b2, t2, _ = clustered([fit, fit * (v - 1)[None, :]], lab)
P(f"label on fitted part s and s x (v_i - 1): slope={b2[0]:+.3f} (t={t2[0]:+.2f}); extra per unit of v={b2[1]:+.3f} (t={t2[1]:+.2f}); "
  f"ratio={b2[1] / b2[0]:+.2f} (1 = effects proportional to the asset's volatility; 0 = same bp for every asset)")
se_ratio = abs(b2[1] / b2[0]) / abs(t2[1])
P(f"approximate standard error of the ratio: {se_ratio:.2f}; t of (ratio - 1): {(b2[1] / b2[0] - 1) / se_ratio:+.2f}")
half = []
for a, bq in ((0, 750), (750, 1500)):
    bb, tq, _ = clustered([fit[a:bq], (fit * (v - 1)[None, :])[a:bq]], lab[a:bq])
    half.append(f"days {a}-{bq - 1}: ratio={bb[1] / bb[0]:+.2f} (t of extra={tq[1]:+.2f})")
P("by half: " + " | ".join(half))
labs = lab / v[None, :]
P("daily Spearman IC of the fitted part with the label and with the label divided by v_i: "
  f"{rowcorr(ranks(fit), RR).mean():+.5f} vs {rowcorr(ranks(fit), ranks(labs)).mean():+.5f}; "
  f"of fitted part x v_i with the label: {rowcorr(ranks(fit * v[None, :]), RR).mean():+.5f}")

with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
    fh.write("\n".join(lines) + "\n")
print("wrote", OUT, file=sys.stderr)
