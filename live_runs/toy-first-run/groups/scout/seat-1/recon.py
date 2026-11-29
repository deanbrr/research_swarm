# /// script
# dependencies = ["numpy"]
# ///
import json, sys, math
import numpy as np
P = sys.argv[1]
R = json.load(open(P))
out = []
def p(s=""): out.append(s)
n = len(R)
p("== STRUCTURE ==")
keysets = {}
for r in R: keysets[tuple(sorted(r))] = keysets.get(tuple(sorted(r)), 0) + 1
p(f"rows: {n}  keysets: {keysets}")
ids = [r["id"] for r in R]
p(f"unique ids: {len(set(ids))}  ids in file order equal train-0000..: {ids == ['train-%04d' % i for i in range(n)]}")
types = {k: sorted({type(r[k]).__name__ for r in R}) for k in ["a", "b", "c", "y"]}
p(f"value types: {types}")
X = np.array([[r["a"], r["b"], r["c"]] for r in R], float); y = np.array([r["y"] for r in R], float)
p(f"non-finite or null cells: a={int((~np.isfinite(X[:,0])).sum())} b={int((~np.isfinite(X[:,1])).sum())} c={int((~np.isfinite(X[:,2])).sum())} y={int((~np.isfinite(y)).sum())}")
p(f"duplicate input triples: {n - len({tuple(x) for x in X.tolist()})}  duplicate full rows: {n - len({tuple(x)+(v,) for x, v in zip(X.tolist(), y.tolist())})}")
for j, k in enumerate("abc"):
    p(f"distinct values {k}: {len(set(X[:,j].tolist()))}  max decimals: {max(len(repr(v).split('.')[-1]) for v in X[:,j].tolist())}")
p(f"distinct values y: {len(set(y.tolist()))}")
p()
p("== DISTRIBUTIONS ==")
def desc(name, v):
    q = np.percentile(v, [0, 1, 5, 25, 50, 75, 95, 99, 100])
    m, s = v.mean(), v.std(ddof=1)
    z = (v - m) / v.std()
    p(f"{name}: mean={m:.4f} sd={s:.4f} skew={np.mean(z**3):.3f} exkurt={np.mean(z**4)-3:.3f} min={q[0]:.3f} p1={q[1]:.3f} p5={q[2]:.3f} p25={q[3]:.3f} p50={q[4]:.3f} p75={q[5]:.3f} p95={q[6]:.3f} p99={q[7]:.3f} max={q[8]:.3f} n|z|>3={int((abs(z)>3).sum())} n|z|>4={int((abs(z)>4).sum())}")
for j, k in enumerate("abc"): desc(k, X[:, j])
desc("y", y)
p(f"train mean of y = {y.mean():.6f}; variance of y on train (ddof=0) = {y.var():.6f}")
p()
p("== DEPENDENCE BETWEEN COLUMNS ==")
C = np.corrcoef(np.column_stack([X, y]).T)
names = ["a", "b", "c", "y"]
for i in range(4):
    for j in range(i+1, 4):
        p(f"pearson({names[i]},{names[j]}) = {C[i,j]:+.4f}")
def rank(v): return np.argsort(np.argsort(v)).astype(float)
for j, k in enumerate("abc"):
    p(f"spearman({k},y) = {np.corrcoef(rank(X[:,j]), rank(y))[0,1]:+.4f}")
p(f"approx 95% band for a zero correlation at n={n}: +/-{1.96/math.sqrt(n):.4f}")
p()
p("== ORDER / TIME DEPENDENCE (file order) ==")
t = np.arange(n, dtype=float)
for nm, v in zip(names, [X[:,0], X[:,1], X[:,2], y]):
    ac = [np.corrcoef(v[:-l], v[l:])[0,1] for l in (1, 2, 3, 5, 10)]
    p(f"{nm}: corr with row index={np.corrcoef(t, v)[0,1]:+.4f}  acf lags1,2,3,5,10=" + ",".join(f"{a:+.4f}" for a in ac))
for nm, v in zip(names, [X[:,0], X[:,1], X[:,2], y]):
    blocks = np.array_split(v, 5)
    p(f"{nm} fifths by file order: means=" + ",".join(f"{b.mean():+.3f}" for b in blocks) + "  sds=" + ",".join(f"{b.std(ddof=1):.3f}" for b in blocks))
p()
p("== WHAT DRIVES y: OLS fits on all 500 rows (in-sample diagnostics, not scores) ==")
def fit(name, cols, labels):
    A = np.column_stack([np.ones(n)] + cols)
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    res = y - A @ beta
    dof = n - A.shape[1]
    s2 = res @ res / dof
    se = np.sqrt(np.diag(s2 * np.linalg.inv(A.T @ A)))
    p(f"[{name}] resid_sd={math.sqrt(s2):.4f} R2={1 - res.var()/y.var():.4f} n_params={A.shape[1]}")
    for l, b, s in zip(["const"] + labels, beta, se):
        p(f"    {name} coef {l}: {b:+.4f} (se {s:.4f}, t={b/s:+.1f})")
    return res
a, b, c = X.T
r_lin = fit("linear", [a, b, c], ["a", "b", "c"])
r_ab = fit("linear_ab_only", [a, b], ["a", "b"])
r_quad = fit("quadratic", [a, b, c, a*a, b*b, c*c, a*b, a*c, b*c], ["a", "b", "c", "a^2", "b^2", "c^2", "a*b", "a*c", "b*c"])
p()
p("== RESIDUALS OF THE LINEAR FIT ==")
desc("linear resid", r_lin)
for nm, v in zip(["a", "b", "c"], [a, b, c]):
    p(f"corr(linear resid, {nm}^2)={np.corrcoef(r_lin, v*v)[0,1]:+.4f}  corr(|resid|, |{nm}|)={np.corrcoef(abs(r_lin), abs(v))[0,1]:+.4f}  corr(resid, sin({nm}))={np.corrcoef(r_lin, np.sin(v))[0,1]:+.4f}  corr(resid, {nm}^3)={np.corrcoef(r_lin, v**3)[0,1]:+.4f}")
p(f"corr(linear resid, a*b)={np.corrcoef(r_lin, a*b)[0,1]:+.4f}  a*c={np.corrcoef(r_lin, a*c)[0,1]:+.4f}  b*c={np.corrcoef(r_lin, b*c)[0,1]:+.4f}")
p(f"linear resid: corr with row index={np.corrcoef(t, r_lin)[0,1]:+.4f}  acf lag1={np.corrcoef(r_lin[:-1], r_lin[1:])[0,1]:+.4f}")
for nm, v in zip(["a", "b", "c"], [a, b, c]):
    o = np.argsort(v); bl = np.array_split(r_lin[o], 5)
    p(f"linear resid by quintile of {nm}: means=" + ",".join(f"{x.mean():+.3f}" for x in bl) + "  sds=" + ",".join(f"{x.std(ddof=1):.3f}" for x in bl))
p()
p("== LEAKAGE CHECKS ==")
idn = np.array([int(i.split('-')[1]) for i in ids], float)
p(f"corr(id number, y)={np.corrcoef(idn, y)[0,1]:+.4f}  corr(id number, linear resid)={np.corrcoef(idn, r_lin)[0,1]:+.4f}")
p(f"candidate interface passes only a,b,c (no id, no y): id is not available at predict time per CANDIDATE.md")
for j, k in enumerate("abc"):
    p(f"max |y - {k}| exact-copy check: rows where y == {k}: {int((y == X[:,j]).sum())}")
print("\n".join(out))
