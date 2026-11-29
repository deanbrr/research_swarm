# /// script
# dependencies = ["numpy"]
# ///
# Stage r1e2 offline diagnostics on train.json and dev per-row series (NOT evaluator scores).
# usage: analysis2.py train.json series_E000005.json series_E000006.json
import json, sys, math
import numpy as np
R = json.load(open(sys.argv[1])); n = len(R)
a, b, c, y = (np.array([r[k] for r in R], float) for k in "abcy")
def ols(A, yy): return np.linalg.lstsq(A, yy, rcond=None)[0]
def base(aa, bb): return [np.ones(len(aa)), aa, bb, aa*aa, aa*bb]
print("== S1 per-row dev squared error, tanh candidate (E000006) minus five-term (E000005), by |a| band")
s5 = json.load(open(sys.argv[2])); s6 = json.load(open(sys.argv[3]))
key = [k for k, v in s5.items() if isinstance(v, list) and k != "unit_ids"][0]
assert s5["unit_ids"] == s6["unit_ids"] and len(s5["unit_ids"]) == n
e5 = np.abs(np.array(s5[key], float)); e6 = np.abs(np.array(s6[key], float)); d = e6 - e5
print(f"S1 series key={key} mean_five={e5.mean():.4f} mean_tanh={e6.mean():.4f}")
for lo, hi in [(0, 0.5), (0.5, 1), (1, 1.5), (1.5, 2), (2, 9)]:
    m = (abs(a) >= lo) & (abs(a) < hi)
    print(f"S1 |a| in [{lo},{hi}) n={int(m.sum())} five={e5[m].mean():.4f} tanh={e6[m].mean():.4f} diff={d[m].mean():+.4f} se={d[m].std(ddof=1)/math.sqrt(m.sum()):.4f} share_of_total_gain={d[m].sum()/d.sum():.3f}")
m = abs(a) <= 2
print(f"S1 |a|<=2 n={int(m.sum())} diff={d[m].mean():+.4f} se={d[m].std(ddof=1)/math.sqrt(m.sum()):.4f}; all rows diff={d.mean():+.4f} se={d.std(ddof=1)/math.sqrt(n):.4f}")
FORMS = {
 "five": lambda aa, bb: base(aa, bb),
 "tanh": lambda aa, bb: base(aa, bb) + [np.tanh(aa)],
 "softsign a/(1+|a|)": lambda aa, bb: base(aa, bb) + [aa/(1+abs(aa))],
 "arctan": lambda aa, bb: base(aa, bb) + [np.arctan(aa)],
 "tanh(a/2)": lambda aa, bb: base(aa, bb) + [np.tanh(aa/2)],
 "tanh(2a)": lambda aa, bb: base(aa, bb) + [np.tanh(2*aa)],
 "sign(a)": lambda aa, bb: base(aa, bb) + [np.sign(aa)],
 "tanh + b*tanh": lambda aa, bb: base(aa, bb) + [np.tanh(aa), bb*np.tanh(aa)],
 "tanh, b*tanh replaces a*b": lambda aa, bb: base(aa, bb)[:4] + [np.tanh(aa), bb*np.tanh(aa)],
 "tanh + b^2": lambda aa, bb: base(aa, bb) + [np.tanh(aa), bb*bb],
 "tanh + tanh(b)": lambda aa, bb: base(aa, bb) + [np.tanh(aa), np.tanh(bb)],
 "tanh + a^3": lambda aa, bb: base(aa, bb) + [np.tanh(aa), aa**3],
 "tanh + a^2*b": lambda aa, bb: base(aa, bb) + [np.tanh(aa), aa*aa*bb],
 "tanh + a*b^2": lambda aa, bb: base(aa, bb) + [np.tanh(aa), aa*bb*bb],
}
def X(f, idx): return np.column_stack(FORMS[f](a[idx], b[idx]))
print("== S2/S3 full-sample fits")
allx = np.arange(n)
for k in FORMS:
    A = X(k, allx); be = ols(A, y); res = y - A @ be; s2 = res @ res / (n - A.shape[1])
    se = np.sqrt(np.diag(s2 * np.linalg.inv(A.T @ A)))
    print(f"FIT [{k}] p={A.shape[1]} resid_sd={math.sqrt(s2):.4f} last_coef={be[-1]:+.4f} last_t={be[-1]/se[-1]:+.2f}")
print("== S2/S3 repeated 10-fold CV, 50 repeats (diff = form minus reference; negative = form better)")
rng = np.random.default_rng(20261129); reps = 50
mse = {k: [] for k in FORMS}
for r in range(reps):
    perm = rng.permutation(n); folds = np.array_split(perm, 10)
    sq = {k: np.zeros(n) for k in FORMS}
    for te in folds:
        tr = np.setdiff1d(perm, te)
        for k in FORMS:
            be = ols(X(k, tr), y[tr]); sq[k][te] = (y[te] - X(k, te) @ be) ** 2
    for k in FORMS: mse[k].append(sq[k].mean())
for ref in ("five", "tanh"):
    mr = np.array(mse[ref])
    print(f"CV reference [{ref}] oof_mse mean={mr.mean():.4f} sd_across_repeats={mr.std(ddof=1):.4f}")
    for k in FORMS:
        if k == ref or (ref == "tanh" and k == "five"): continue
        dd = np.array(mse[k]) - mr
        print(f"CV [{k}] vs [{ref}] oof_mse={np.mean(mse[k]):.4f} diff mean={dd.mean():+.4f} sd_across_repeats={dd.std(ddof=1):.4f} repeats_better={int((dd<0).sum())}/{reps}")
print("== S2/S3 held-out tail: fit on |a|<=2, predict |a|>2 rows (and without the |a|>3 row)")
inn = np.where(abs(a) <= 2)[0]; out = np.where(abs(a) > 2)[0]; o2 = np.where((abs(a) > 2) & (abs(a) <= 3))[0]
et = {}
for k in FORMS:
    be = ols(X(k, inn), y[inn]); et[k] = (y[out] - X(k, out) @ be) ** 2
    e2 = (y[o2] - X(k, o2) @ be) ** 2
    dd = et[k] - et["tanh"] if "tanh" in et else et[k] * 0
    print(f"TAIL [{k}] n={len(out)} tail_mse={et[k].mean():.4f} diff_vs_five={(et[k]-et['five']).mean():+.4f} diff_vs_tanh={dd.mean():+.4f} without_a>3_row={e2.mean():.4f}")
print("== S4 residuals of the full-sample tanh model by bins of a, b, c (mean, se)")
A = X("tanh", allx); res = y - A @ ols(A, y)
for nm, v in (("a", a), ("b", b), ("c", c)):
    qs = np.quantile(v, np.linspace(0, 1, 9))
    for i in range(8):
        m = (v >= qs[i]) & (v <= qs[i+1]) if i == 7 else (v >= qs[i]) & (v < qs[i+1])
        print(f"S4 {nm} bin{i} [{qs[i]:+.2f},{qs[i+1]:+.2f}] n={int(m.sum())} resid_mean={res[m].mean():+.4f} se={res[m].std(ddof=1)/math.sqrt(m.sum()):.4f} resid_var={res[m].var(ddof=1):.4f}")
print(f"S4 corr(resid, c)={np.corrcoef(res, c)[0,1]:+.4f} corr(resid^2, |a|)={np.corrcoef(res**2, abs(a))[0,1]:+.4f} corr(resid^2, |b|)={np.corrcoef(res**2, abs(b))[0,1]:+.4f} corr(resid^2, |c|)={np.corrcoef(res**2, abs(c))[0,1]:+.4f}")
