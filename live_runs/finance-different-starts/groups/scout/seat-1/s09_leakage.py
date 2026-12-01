"""scout.1 / s09: ways a careless candidate could leak or fool itself on the public dev file.
(1) alignment: what each wrong pairing of features and returns measures;
(2) in-sample fitting: how much apparent dependence a fitted model shows on the days it was
    fitted on, against days it was not fitted on and against a placebo label (days shuffled);
(3) selection among features: the size of the best of several noise features.
Dependence is measured as the daily cross-sectional Spearman IC with the label. No trading
rule is scored here.  Reads ONLY train.npz.

Regenerate:
  uv run --no-project --python 3.12 --with numpy --with scipy python -I <this file>
Output: out/s09_leakage.txt
"""
import os
import sys
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = ("C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/"
        "e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/fin-problem/data/public/train.npz")
OUT = os.path.join(HERE, "out", "s09_leakage.txt")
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


def rowcorr(a, b):
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    return (a * b).sum(axis=1) / np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))


def ranks(a):
    return stats.rankdata(a, axis=1)


def tstat(v):
    v = np.asarray(v, dtype=float)
    return v.mean() / (v.std(ddof=1) / np.sqrt(v.size))


def mean_ic(pred, lab):
    """Mean daily Spearman IC between a [n, N] prediction and a [n, N] label."""
    return float(rowcorr(ranks(pred), ranks(lab)).mean())


P("== s09 leakage and self-deception checks (public dev split) ==")
P()
P("-- (1) alignment --")
P("In the candidate interface returns_hist[s] is the label of features_hist[s] and returns_hist has one row fewer.")
P("Mean daily Spearman IC of each pairing, with t (iid days):")
P("feat   correct: f[s] with r[s]   wrong A: f[s+1] with r[s]   wrong B: f[s-1] with r[s]   wrong A keeps   wrong B keeps")
P("       (the label)               (feature paired with the     (trading on yesterday's     (share of the    (share of the")
P("                                  return already realised)     feature row)                correct IC)      correct IC)")
RR = ranks(R)
for k in range(F):
    rk = ranks(X[:, :, k])
    c0 = rowcorr(rk, RR)
    cA = rowcorr(rk[1:], RR[:-1])
    cB = rowcorr(rk[:-1], RR[1:])
    keepA = cA.mean() / c0.mean() if abs(tstat(c0)) > 2.5 else float("nan")
    keepB = cB.mean() / c0.mean() if abs(tstat(c0)) > 2.5 else float("nan")
    P(f"f{k:02d} {c0.mean():+9.4f} (t={tstat(c0):+6.2f}) {cA.mean():+12.4f} (t={tstat(cA):+6.2f}) {cB.mean():+12.4f} (t={tstat(cB):+6.2f}) {keepA:12.2f} {keepB:14.2f}")
P("largest |IC| of any feature with the return already realised on the decision day (wrong A): "
  f"{max(abs(rowcorr(ranks(X[1:, :, k]), RR[:-1]).mean()) for k in range(F)):.4f}")

P()
P("-- (2) in-sample fitting --")
P("Each model is fitted by least squares on the market-demeaned label, then judged by the mean daily Spearman IC of its")
P("prediction with the label: on the days it was fitted on (in-sample) and on the other half of the period (out-of-sample).")
P("placebo = the same fit after the label is permuted across the 40 assets independently on every day (seed 0, mean of")
P("20 permutations): every relation of the label to the features and to the identity of the asset is destroyed, so")
P("whatever IC the placebo shows on the days it was fitted on is noise that the fit has absorbed.")


def quad(Xb):
    """12 features, their squares and pairwise products (12 + 78 = 90 columns); products demeaned per day."""
    cols = [Xb[:, :, k] for k in range(F)]
    for a in range(F):
        for b in range(a, F):
            c = Xb[:, :, a] * Xb[:, :, b]
            cols.append(c - c.mean(axis=1, keepdims=True))
    return np.stack(cols, axis=2)


def fit_predict(kind, Xtr, ytr, Xte):
    """Least-squares fit on (Xtr [n,N,p], ytr [n,N]); returns predictions for Xtr and for Xte."""
    if kind == "asset_means":                      # 40 free numbers: one constant tilt per asset
        mu = ytr.mean(axis=0)
        return np.tile(mu, (Xtr.shape[0], 1)), np.tile(mu, (Xte.shape[0], 1))
    if kind in ("pooled12", "pooled_quadratic"):   # 12 or 90 free numbers shared by all assets
        p = Xtr.shape[2]
        A = Xtr.reshape(-1, p)
        b = np.linalg.solve(A.T @ A, A.T @ ytr.ravel())
        return Xtr @ b, Xte @ b
    if kind == "per_asset12":                      # 480 free numbers: 12 slopes for each asset
        ptr = np.empty(Xtr.shape[:2])
        pte = np.empty(Xte.shape[:2])
        for i in range(N):
            A = Xtr[:, i, :]
            b = np.linalg.solve(A.T @ A, A.T @ ytr[:, i])
            ptr[:, i] = A @ b
            pte[:, i] = Xte[:, i, :] @ b
        return ptr, pte
    raise ValueError(kind)


Xq = quad(np.clip(Xc, -5, 5))        # f05 has burst days: clip at +/-5 so products are not dominated by them
halves = ((slice(0, 750), slice(750, 1500)), (slice(750, 1500), slice(0, 750)))
rng = np.random.default_rng(0)
placebos = []
for _ in range(20):
    Rp = np.empty_like(Rx)
    for t in range(T):
        Rp[t] = Rx[t, rng.permutation(N)]
    placebos.append(Rp)
P()
P("model              free_numbers   IC_in_sample_full   IC_in_sample_half   IC_out_of_sample_half   placebo_IC_in_sample_full   placebo_IC_out_of_sample_half")
for kind, npar in (("asset_means", 40), ("pooled12", 12), ("pooled_quadratic", 90), ("per_asset12", 480)):
    Xuse = Xq if kind == "pooled_quadratic" else Xc
    pfull, _ = fit_predict(kind, Xuse, Rx, Xuse[:1])
    ic_full = mean_ic(pfull, Rx)
    ins, oos = [], []
    for tr, te in halves:
        a, b = fit_predict(kind, Xuse[tr], Rx[tr], Xuse[te])
        ins.append(mean_ic(a, Rx[tr]))
        oos.append(mean_ic(b, Rx[te]))
    pin, pout = [], []
    for Rp in placebos:
        a, _ = fit_predict(kind, Xuse, Rp, Xuse[:1])
        pin.append(mean_ic(a, Rp))
        tr, te = halves[0]
        _, b = fit_predict(kind, Xuse[tr], Rp[tr], Xuse[te])
        pout.append(mean_ic(b, Rp[te]))
    P(f"{kind:18s} {npar:12d} {ic_full:+19.4f} {np.mean(ins):+19.4f} {np.mean(oos):+23.4f} {np.mean(pin):+27.4f} {np.mean(pout):+31.4f}")
P("reference: the standard error of a mean daily IC is about 0.0041 over 1500 days and 0.0058 over 750 days")
P("IC_in_sample_half and IC_out_of_sample_half are means over the two directions (fit on days 0-749, judge on 750-1499, and the reverse)")

P()
P("-- (2a) memorisation --")
rows = X.reshape(T * N, F)
urows = np.unique(z["features"].reshape(T * N, F), axis=0).shape[0]
udays = np.unique(z["features"].reshape(T, N * F), axis=0).shape[0]
P(f"distinct 12-feature rows among the {T * N} (day, asset) cells: {urows}; distinct daily feature panels among the {T} days: {udays}")
P("every (day, asset) row of the dev features is unique, so a model with enough capacity that is fitted on the dev data can")
P("recognise each dev row and return its label: on the dev split such a model's IC is 1 by construction, whatever it would do on new days.")
# nearest neighbour illustration on standardised features: leave-one-day-out vs self-match
Zs = (rows - rows.mean(axis=0)) / rows.std(axis=0)
yy = Rx.ravel()
rs = np.random.default_rng(0)
days = rs.choice(T, size=60, replace=False)
pred_self = np.empty((days.size, N))
pred_loo = np.empty((days.size, N))
dayid = np.repeat(np.arange(T), N)
for j, d in enumerate(days):
    q = Zs[d * N:(d + 1) * N]
    d2 = ((q[:, None, :] - Zs[None, :, :]) ** 2).sum(axis=2)          # [N, T*N]
    pred_self[j] = yy[np.argmin(d2, axis=1)]
    d2[:, dayid == d] = np.inf
    pred_loo[j] = yy[np.argmin(d2, axis=1)]
lab_d = Rx[days]
P(f"1-nearest-neighbour on the 12 standardised features, 60 random days (seed 0): mean daily Spearman IC when the day itself is in the "
  f"fitted data = {mean_ic(pred_self, lab_d):+.4f}; when that day is held out = {mean_ic(pred_loo, lab_d):+.4f} (se about {0.16 / np.sqrt(60):.3f})")

P()
P("-- (2b) the constant per-asset tilt in detail --")
mu = Rx.mean(axis=0) * 1e4
P(f"per-asset mean of the market-demeaned label over the dev period, bp per day: min={mu.min():+.2f} max={mu.max():+.2f} sd across assets={mu.std():.2f}")
se = Rx.std(axis=0, ddof=1) / np.sqrt(T) * 1e4
P(f"standard error of one asset's mean: {se.mean():.2f} bp per day; chi2 of the 40 means against zero = {((mu / se) ** 2).sum():.1f} on about 39 df (p={stats.chi2.sf(((mu / se) ** 2).sum(), 39):.3f})")
m1, m2 = Rx[:750].mean(axis=0), Rx[750:].mean(axis=0)
P(f"correlation across the 40 assets between the mean in days 0-749 and the mean in days 750-1499: Pearson={np.corrcoef(m1, m2)[0, 1]:+.3f} Spearman={stats.spearmanr(m1, m2)[0]:+.3f} (sd under no persistence {1 / np.sqrt(N - 1):.3f})")
P("the same after removing what the 12 features explain (residual of the pooled 12-feature regression):")
A = Xc.reshape(T * N, F)
b, *_ = np.linalg.lstsq(A, Rx.ravel(), rcond=None)
res = (Rx.ravel() - A @ b).reshape(T, N)
mr = res.mean(axis=0) * 1e4
P(f"  per-asset mean residual, bp per day: sd across assets={mr.std():.2f}; chi2={((mr / se) ** 2).sum():.1f} (p={stats.chi2.sf(((mr / se) ** 2).sum(), 39):.3f}); "
  f"split-half correlation Pearson={np.corrcoef(res[:750].mean(axis=0), res[750:].mean(axis=0))[0, 1]:+.3f}")
fm = (A @ b).reshape(T, N).mean(axis=0) * 1e4
P(f"  per-asset mean of the fitted part, bp per day: sd across assets={fm.std():.2f}; correlation with the per-asset mean label: {np.corrcoef(fm, mu)[0, 1]:+.3f}")

P()
P("-- (3) selection among features --")
P("mean daily IC of the eight features whose IC is not distinguishable from zero (f00 f02 f04 f07 f08 f09 f10 f11):")
null = (0, 2, 4, 7, 8, 9, 10, 11)
icn = np.array([rowcorr(ranks(X[:, :, k]), RR) for k in null])
P("full period: " + " ".join(f"f{k:02d}:{icn[j].mean():+.4f}" for j, k in enumerate(null)) + f"; largest |.| = {np.abs(icn.mean(axis=1)).max():.4f}")
for a, b in ((0, 355), (355, 710), (710, 1065), (1065, 1420)):
    v = icn[:, a:b].mean(axis=1)
    j = int(np.argmax(np.abs(v)))
    P(f"days {a}-{b - 1} (355 days, the length of a held-out slice): largest |mean IC| among the eight = {abs(v[j]):.4f} (f{null[j]:02d}, sign {'+' if v[j] > 0 else '-'}); "
      f"the same feature on the next 355 days: {icn[j, b:b + 355].mean() if b + 355 <= T else float('nan'):+.4f}")
P(f"for scale: mean IC of f03 (the incumbent's feature) on the same four 355-day windows: " + " ".join(
    f"{rowcorr(ranks(X[a:b, :, 3]), RR[a:b]).mean():+.4f}" for a, b in ((0, 355), (355, 710), (710, 1065), (1065, 1420))))
P(f"standard error of a mean daily IC over 355 days: about {0.16 / np.sqrt(355):.4f}")

with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
    fh.write("\n".join(lines) + "\n")
print("wrote", OUT, file=sys.stderr)
