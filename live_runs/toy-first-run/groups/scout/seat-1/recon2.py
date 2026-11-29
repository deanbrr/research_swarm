# /// script
# dependencies = ["numpy"]
# ///
# Residual structure after the reduced model y ~ 1 + a + b + a^2 + a*b (in-sample diagnostics of train.json; not scores).
import json, sys, math
import numpy as np
R = json.load(open(sys.argv[1])); n = len(R)
a, b, c, y = (np.array([r[k] for r in R], float) for k in "abcy")
out = []
def p(s=""): out.append(s)
def fit(name, cols, labels):
    A = np.column_stack([np.ones(n)] + cols)
    be, *_ = np.linalg.lstsq(A, y, rcond=None)
    res = y - A @ be; s2 = res @ res / (n - A.shape[1])
    se = np.sqrt(np.diag(s2 * np.linalg.inv(A.T @ A)))
    p(f"[{name}] resid_sd={math.sqrt(s2):.4f} R2={1 - res.var()/y.var():.4f} n_params={A.shape[1]}  " + "  ".join(f"{l}={v:+.4f}(se {s:.4f})" for l, v, s in zip(["const"] + labels, be, se)))
    return res
p("== REDUCED MODELS ==")
r = fit("reduced a,b,a^2,a*b", [a, b, a*a, a*b], ["a", "b", "a^2", "a*b"])
fit("no a^2: a,b,a*b", [a, b, a*b], ["a", "b", "a*b"])
fit("no a*b: a,b,a^2", [a, b, a*a], ["a", "b", "a^2"])
fit("|a| instead of a^2", [a, b, abs(a), a*b], ["a", "b", "|a|", "a*b"])
fit("reduced + cubic terms", [a, b, a*a, a*b, a**3, b**3, a*a*b, a*b*b], ["a", "b", "a^2", "a*b", "a^3", "b^3", "a^2*b", "a*b^2"])
fit("reduced + all c terms", [a, b, a*a, a*b, c, c*c, a*c, b*c, a*b*c], ["a", "b", "a^2", "a*b", "c", "c^2", "a*c", "b*c", "a*b*c"])
p()
p("== RESIDUAL OF REDUCED MODEL ==")
z = (r - r.mean()) / r.std()
q = np.percentile(r, [0, 1, 5, 25, 50, 75, 95, 99, 100])
p(f"reduced resid: sd={r.std(ddof=5):.4f} skew={np.mean(z**3):+.3f} exkurt={np.mean(z**4)-3:+.3f} min={q[0]:.3f} p1={q[1]:.3f} p5={q[2]:.3f} p50={q[4]:.3f} p95={q[6]:.3f} p99={q[7]:.3f} max={q[8]:.3f} n|z|>3={int((abs(z)>3).sum())} n|z|>4={int((abs(z)>4).sum())}")
p(f"expected n|z|>3 under a normal at n={n}: {n*0.0027:.2f}; se of skew ~{math.sqrt(6/n):.3f}, se of exkurt ~{math.sqrt(24/n):.3f}")
top = np.argsort(-abs(r))[:5]
p("five largest |reduced resid| rows: " + "; ".join(f"{R[i]['id']} a={a[i]:+.2f} b={b[i]:+.2f} c={c[i]:+.2f} y={y[i]:+.2f} resid={r[i]:+.2f}" for i in top))
for nm, v in zip("abc", [a, b, c]):
    o = np.argsort(v); bl = np.array_split(r[o], 5)
    p(f"reduced resid by quintile of {nm}: means=" + ",".join(f"{x.mean():+.3f}" for x in bl) + "  sds=" + ",".join(f"{x.std(ddof=1):.3f}" for x in bl))
    p(f"   corr(resid,{nm})={np.corrcoef(r, v)[0,1]:+.4f} corr(resid,{nm}^2)={np.corrcoef(r, v*v)[0,1]:+.4f} corr(resid,{nm}^3)={np.corrcoef(r, v**3)[0,1]:+.4f} corr(|resid|,|{nm}|)={np.corrcoef(abs(r), abs(v))[0,1]:+.4f} corr(resid^2,{nm})={np.corrcoef(r*r, v)[0,1]:+.4f}")
p(f"corr(resid, a*c)={np.corrcoef(r, a*c)[0,1]:+.4f} corr(resid, b*c)={np.corrcoef(r, b*c)[0,1]:+.4f} corr(resid, b^2)={np.corrcoef(r, b*b)[0,1]:+.4f} corr(resid, a*b*c)={np.corrcoef(r, a*b*c)[0,1]:+.4f}")
t = np.arange(n, dtype=float)
p(f"reduced resid vs file order: corr with row index={np.corrcoef(t, r)[0,1]:+.4f} acf lag1={np.corrcoef(r[:-1], r[1:])[0,1]:+.4f} lag2={np.corrcoef(r[:-2], r[2:])[0,1]:+.4f}; fifths means=" + ",".join(f"{x.mean():+.3f}" for x in np.array_split(r, 5)) + " sds=" + ",".join(f"{x.std(ddof=1):.3f}" for x in np.array_split(r, 5)))
p(f"approx 95% band for a zero correlation at n={n}: +/-{1.96/math.sqrt(n):.4f}")
p()
p("== NEAREST-NEIGHBOUR CHECK FOR LEFTOVER STRUCTURE ==")
def knn_r2(cols, k=15):
    Z = np.column_stack(cols); Z = (Z - Z.mean(0)) / Z.std(0)
    d = ((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1); np.fill_diagonal(d, np.inf)
    idx = np.argsort(d, 1)[:, :k]
    pred = r[idx].mean(1)
    return 1 - ((r - pred) ** 2).mean() / r.var()
rng = np.random.default_rng(0)
null = [0.0]
for nm, cols in [("(a,b)", [a, b]), ("(a,b,c)", [a, b, c]), ("(c)", [c])]:
    p(f"leave-one-out 15-NN R2 of reduced resid on {nm}: {knn_r2(cols):+.4f}")
perm = []
for _ in range(200):
    rr = rng.permutation(r); Z = np.column_stack([a, b]); Z = (Z - Z.mean(0)) / Z.std(0)
    d = ((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1); np.fill_diagonal(d, np.inf)
    idx = np.argsort(d, 1)[:, :15]
    perm.append(1 - ((rr - rr[idx].mean(1)) ** 2).mean() / rr.var())
p(f"same statistic on (a,b) with resid permuted, 200 draws (seed 0): mean={np.mean(perm):+.4f} p95={np.percentile(perm,95):+.4f} max={np.max(perm):+.4f}")
p()
p("== SUPPORT OF INPUTS (extrapolation exposure) ==")
p(f"rows with |a|>2: {int((abs(a)>2).sum())}  |b|>2: {int((abs(b)>2).sum())}  |c|>2: {int((abs(c)>2).sum())}  |a|>2 and |b|>1: {int(((abs(a)>2)&(abs(b)>1)).sum())}  |a|>1.5 and |b|>1.5: {int(((abs(a)>1.5)&(abs(b)>1.5)).sum())}")
A = np.column_stack([np.ones(n), a, b, a*a, a*b]); be, *_ = np.linalg.lstsq(A, y, rcond=None)
g = [(-4, -4), (4, 4), (-4, 4), (4, -4), (6, 6), (-6, 6)]
p("reduced-model fitted value at far input points (a,b): " + "; ".join(f"({u},{v})->{be @ np.array([1, u, v, u*u, u*v]):+.1f}" for u, v in g) + "   [health gate is |prediction| > 1000]")
print("\n".join(out))
