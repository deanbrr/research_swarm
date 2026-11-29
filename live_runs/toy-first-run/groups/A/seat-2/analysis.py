# /// script
# dependencies = ["numpy"]
# ///
# Offline fit diagnostics on train.json (NOT evaluator scores).
import json, sys, math
import numpy as np
R = json.load(open(sys.argv[1])); n = len(R)
a, b, c, y = (np.array([r[k] for r in R], float) for k in "abcy")
EXTRA = {"five": None, "a^3": lambda x: x**3, "sin": np.sin, "tanh": np.tanh}
def X(aa, bb, f):
    cols = [np.ones(len(aa)), aa, bb, aa*aa, aa*bb]
    if f is not None: cols.append(f(aa))
    return np.column_stack(cols)
def ols(A, yy): return np.linalg.lstsq(A, yy, rcond=None)[0]
print(f"n={n} a range [{a.min():.4f}, {a.max():.4f}] b range [{b.min():.4f}, {b.max():.4f}]")
print("== E1 full-sample fits")
coef = {}
for k, f in EXTRA.items():
    A = X(a, b, f); be = ols(A, y); res = y - A @ be
    s2 = res @ res / (n - A.shape[1]); se = np.sqrt(np.diag(s2 * np.linalg.inv(A.T @ A)))
    coef[k] = be
    print(f"E1 [{k}] resid_sd={math.sqrt(s2):.4f} insample_mse={res@res/n:.4f} coefs=" + " ".join(f"{v:+.6f}" for v in be) + f" last_t={be[-1]/se[-1]:+.2f}")
print("== E2 repeated 10-fold CV, 50 repeats, paired OOF MSE (diff = form minus five; negative = form better)")
rng = np.random.default_rng(20261128); reps = 50
mse = {k: [] for k in EXTRA}
for r in range(reps):
    perm = rng.permutation(n); folds = np.array_split(perm, 10)
    sq = {k: np.zeros(n) for k in EXTRA}
    for te in folds:
        tr = np.setdiff1d(perm, te)
        for k, f in EXTRA.items():
            be = ols(X(a[tr], b[tr], f), y[tr]); sq[k][te] = (y[te] - X(a[te], b[te], f) @ be) ** 2
    for k in EXTRA: mse[k].append(sq[k].mean())
m5 = np.array(mse["five"])
print(f"E2 [five] oof_mse mean={m5.mean():.4f} sd_across_repeats={m5.std(ddof=1):.4f}")
for k in ["a^3", "sin", "tanh"]:
    d = np.array(mse[k]) - m5
    print(f"E2 [{k}] oof_mse mean={np.mean(mse[k]):.4f} diff_vs_five mean={d.mean():+.4f} sd_across_repeats={d.std(ddof=1):.4f} min={d.min():+.4f} max={d.max():+.4f} repeats_better={int((d<0).sum())}/{reps}")
# per-row paired SE of the difference in one fixed partition (noise from rows, not partitions)
perm = np.random.default_rng(1).permutation(n); folds = np.array_split(perm, 10)
sq = {k: np.zeros(n) for k in EXTRA}
for te in folds:
    tr = np.setdiff1d(perm, te)
    for k, f in EXTRA.items():
        be = ols(X(a[tr], b[tr], f), y[tr]); sq[k][te] = (y[te] - X(a[te], b[te], f) @ be) ** 2
for k in ["a^3", "sin", "tanh"]:
    d = sq[k] - sq["five"]
    print(f"E2b [{k}] one partition: row-paired diff mean={d.mean():+.4f} se_over_rows={d.std(ddof=1)/math.sqrt(n):.4f}; inside |a|<=2 mean={d[abs(a)<=2].mean():+.4f} (n={int((abs(a)<=2).sum())}); |a|>2 mean={d[abs(a)>2].mean():+.4f} (n={int((abs(a)>2).sum())})")
print("== E3 grid predictions from full-sample fits (unclipped)")
for bb in (-2.0, 0.0, 2.0):
    for aa in np.arange(-6, 6.01, 1.0):
        p = {k: float((X(np.array([aa]), np.array([bb]), f) @ coef[k])[0]) for k, f in EXTRA.items()}
        aug = [p["a^3"], p["sin"], p["tanh"]]; spread = max(aug) - min(aug)
        print(f"E3 a={aa:+.0f} b={bb:+.0f} five={p['five']:+.2f} a^3={p['a^3']:+.2f} sin={p['sin']:+.2f} tanh={p['tanh']:+.2f} aug_spread={spread:.2f}{' DIVERGE>1' if spread > 1 else ''}")
print("== E4 red team: fit on |a|<=2, predict the |a|>2 rows")
inn = abs(a) <= 2; out = ~inn
e5 = None
for k, f in EXTRA.items():
    be = ols(X(a[inn], b[inn], f), y[inn]); e = (y[out] - X(a[out], b[out], f) @ be) ** 2
    if k == "five": e5 = e
    d = e - e5
    print(f"E4 [{k}] n_tail={int(out.sum())} tail_mse={e.mean():.4f} diff_vs_five={d.mean():+.4f} se={d.std(ddof=1)/math.sqrt(out.sum()):.4f} rows_better={int((d<0).sum())} max_sq_err={e.max():.2f} extra_coef={be[-1]:+.4f}")
# same with the single |a|>3 row removed
o2 = out & (abs(a) <= 3); e5 = None
for k, f in EXTRA.items():
    be = ols(X(a[inn], b[inn], f), y[inn]); e = (y[o2] - X(a[o2], b[o2], f) @ be) ** 2
    if k == "five": e5 = e
    print(f"E4b [{k}] tail without |a|>3 row: n={int(o2.sum())} tail_mse={e.mean():.4f} diff_vs_five={(e-e5).mean():+.4f}")
