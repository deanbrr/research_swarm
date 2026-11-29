# /// script
# dependencies = ["numpy"]
# ///
# Model-free noise-floor estimates for y | inputs on train.json, plus a synthetic bias check.
import json, sys
import numpy as np
R = json.load(open(sys.argv[1])); n = len(R)
a, b, c, y = (np.array([r[k] for r in R], float) for k in "abcy")
def p(s=""): print(s)
def std(cols):
    Z = np.column_stack(cols); return (Z - Z.mean(0)) / Z.std(0)
def dist(Z):
    d = ((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1); np.fill_diagonal(d, np.inf); return d
def nn_terms(Z, yy):
    j = dist(Z).argmin(1); return 0.5 * (yy - yy[j]) ** 2
def ll_terms(Z, yy, k=20):
    # leave-one-out local-linear: plane through k nearest neighbours, squared prediction error / (1 + leverage)
    idx = np.argsort(dist(Z), 1)[:, :k]; out = np.empty(len(yy))
    for i in range(len(yy)):
        X = np.column_stack([np.ones(k), Z[idx[i]] - Z[i]])
        G = np.linalg.pinv(X.T @ X); be = G @ X.T @ yy[idx[i]]
        out[i] = (yy[i] - be[0]) ** 2 / (1.0 + G[0, 0])
    return out
def ci(t, rng, B=2000):
    m = t[rng.integers(0, len(t), (B, len(t)))].mean(1); return np.percentile(m, [2.5, 97.5])
rng = np.random.default_rng(0)
core = (abs(a) <= 1) & (abs(b) <= 1)
p("== NOISE FLOOR ON REAL DATA (variance units; bootstrap 2000 resamples of per-row terms, seed 0) ==")
p(f"n={n} core(|a|<=1,|b|<=1) rows={int(core.sum())} shell rows={int((~core).sum())} var(y)={y.var():.4f}")
real = {}
for nm, cols in [("(a,b)", [a, b]), ("(a,b,c)", [a, b, c])]:
    Z = std(cols)
    for est, fn in [("NN1-diff", nn_terms), ("local-linear k=20", ll_terms)]:
        t = fn(Z, y); real[(nm, est)] = t
        for reg, m in [("all", np.ones(n, bool)), ("core", core), ("shell", ~core)]:
            lo, hi = ci(t[m], rng)
            p(f"REAL {est} on {nm} region={reg}: floor={t[m].mean():.4f} ci95=[{lo:.4f}, {hi:.4f}] n={int(m.sum())}")
p()
p("== SYNTHETIC BIAS CHECK (real inputs, n=500; surface = OLS quadratic in a,b fitted to real y, used only as a slope-matched surface; known noise) ==")
A = np.column_stack([np.ones(n), a, b, a*a, a*b, b*b]); be, *_ = np.linalg.lstsq(A, y, rcond=None); f = A @ be
p(f"synthetic surface variance={f.var():.4f} (real var(y)={y.var():.4f})")
bias = {}
for s2 in [1.0, 0.5]:
    for nm, cols in [("(a,b)", [a, b]), ("(a,b,c)", [a, b, c])]:
        Z = std(cols)
        for est, fn in [("NN1-diff", nn_terms), ("local-linear k=20", ll_terms)]:
            reps = 200; v = np.empty((reps, 3))
            g = np.random.default_rng(1)
            for r in range(reps):
                t = fn(Z, f + g.normal(0, np.sqrt(s2), n)); v[r] = [t.mean(), t[core].mean(), t[~core].mean()]
            m = v.mean(0); sd = v.std(0, ddof=1); bias[(s2, nm, est)] = m - s2
            p(f"SYNTH true_s2={s2:.2f} {est} on {nm}: mean_est all={m[0]:.4f} core={m[1]:.4f} shell={m[2]:.4f} | bias all={m[0]-s2:+.4f} core={m[1]-s2:+.4f} shell={m[2]-s2:+.4f} | sd_over_reps all={sd[0]:.4f} core={sd[1]:.4f} shell={sd[2]:.4f} reps={reps}")
p()
p("== BIAS-CORRECTED REAL FLOOR (real estimate minus synthetic bias at true_s2=1.00; interval = real bootstrap ci shifted) ==")
rng = np.random.default_rng(0)
for (nm, est), t in real.items():
    bz = bias[(1.0, nm, est)]
    for k, (reg, m) in enumerate([("all", np.ones(n, bool)), ("core", core), ("shell", ~core)]):
        lo, hi = ci(t[m], rng)
        p(f"CORRECTED {est} on {nm} region={reg}: floor={t[m].mean()-bz[k]:.4f} ci95=[{lo-bz[k]:.4f}, {hi-bz[k]:.4f}] (bias removed {bz[k]:+.4f})")
