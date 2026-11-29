# /// script
# dependencies = ["numpy"]
# ///
# r1e2 X2: how often does a searched sixth term "win" out-of-fold when the truth is exactly the five-term surface?
# Parametric simulation on the real inputs (n=500). Null truth = five-term OLS fit + N(0, s2). Alt truth = five-term + tanh(a) fit + N(0, s2).
# Also: bias of the model-free floor estimators on a rougher surface (five-term + sine ripple of known variance).
import json, sys
import numpy as np
R = json.load(open(sys.argv[1])); n = len(R)
a, b, c, y = (np.array([r[k] for r in R], float) for k in "abcy")
one = np.ones(n)
X5 = np.column_stack([one, a, b, a*a, a*b])
EXTRA = {"tanh(a)": np.tanh(a), "a^3": a**3, "sin(a)": np.sin(a), "b^2": b*b, "c": c, "tanh(b)": np.tanh(b)}
A3 = ["tanh(a)", "a^3", "sin(a)"]
fold = np.random.default_rng(0).permutation(n) % 10
def oof_ins(X, yy):
    w = np.linalg.lstsq(X, yy, rcond=None)[0]; ins = ((yy - X @ w) ** 2).mean(); pr = np.empty(n)
    for k in range(10):
        te = fold == k; wk = np.linalg.lstsq(X[~te], yy[~te], rcond=None)[0]; pr[te] = X[te] @ wk
    return ins, ((yy - pr) ** 2).mean()
def gains(yy):
    i5, o5 = oof_ins(X5, yy); out = {}
    for nm, col in EXTRA.items():
        i6, o6 = oof_ins(np.column_stack([X5, col]), yy); out[nm] = (i6 - i5, o6 - o5)
    return out
w5 = np.linalg.lstsq(X5, y, rcond=None)[0]; f5 = X5 @ w5; s2_5 = ((y - f5) ** 2).sum() / (n - 5)
X6 = np.column_stack([X5, np.tanh(a)]); w6 = np.linalg.lstsq(X6, y, rcond=None)[0]; f6 = X6 @ w6; s2_6 = ((y - f6) ** 2).sum() / (n - 6)
obs = gains(y)
print(f"== OBSERVED on real y (one 10-fold partition, seed 0): gain = six-term minus five-term MSE, negative = better ==")
for nm, (gi, go) in obs.items(): print(f"OBS sixth term {nm}: insample_gain={gi:+.4f} oof_gain={go:+.4f}")
obs_best3 = min(obs[k][1] for k in A3); obs_best6 = min(v[1] for v in obs.values())
print(f"OBS best oof_gain among a-curvature terms (tanh(a), a^3, sin(a))={obs_best3:+.4f}; best among all six searched terms={obs_best6:+.4f}")
print(f"signal variance of the fitted tanh six-term surface beyond the five-term fit: var(f6-f5)={((f6-f5)**2).mean():.4f}; residual variance five-term={s2_5:.4f} six-term={s2_6:.4f}")
REPS = 1000
for lab, f, s2 in [("NULL truth=five-term", f5, s2_5), ("ALT truth=five-term+tanh(a)", f6, s2_6)]:
    g = np.random.default_rng(7); T = np.empty((REPS, len(EXTRA), 2))
    for r in range(REPS):
        d = gains(f + g.normal(0, np.sqrt(s2), n)); T[r] = [d[k] for k in EXTRA]
    names = list(EXTRA); it = names.index("tanh(a)"); i3 = [names.index(k) for k in A3]
    print()
    print(f"== {lab}, noise variance {s2:.4f}, {REPS} simulated outcome vectors on the real inputs ==")
    print(f"SIM {lab}: tanh(a) term alone: mean insample_gain={T[:, it, 0].mean():+.4f} mean oof_gain={T[:, it, 1].mean():+.4f} sd oof_gain={T[:, it, 1].std(ddof=1):.4f}")
    print(f"SIM {lab}: P(tanh(a) oof_gain <= observed {obs['tanh(a)'][1]:+.4f}) = {(T[:, it, 1] <= obs['tanh(a)'][1]).mean():.4f}")
    b3 = T[:, i3, 1].min(1); b6 = T[:, :, 1].min(1)
    print(f"SIM {lab}: best of 3 a-curvature terms: mean best oof_gain={b3.mean():+.4f}; P(best <= observed {obs_best3:+.4f}) = {(b3 <= obs_best3).mean():.4f}; P(best < 0) = {(b3 < 0).mean():.4f}")
    print(f"SIM {lab}: best of all 6 searched terms: mean best oof_gain={b6.mean():+.4f}; P(best <= observed {obs_best6:+.4f}) = {(b6 <= obs_best6).mean():.4f}; P(best < 0) = {(b6 < 0).mean():.4f}")
    sel = T[np.arange(REPS), T[:, :, 1].argmin(1), 0]
    print(f"SIM {lab}: insample_gain of the term chosen by oof (best of 6): mean={sel.mean():+.4f}")
# floor estimators on a rougher surface
def std(cols):
    Z = np.column_stack(cols); return (Z - Z.mean(0)) / Z.std(0)
def dist(Z):
    d = ((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1); np.fill_diagonal(d, np.inf); return d
Z = std([a, b]); D = dist(Z); J = D.argmin(1); IDX = np.argsort(D, 1)[:, :20]
PINV = []
for i in range(n):
    X = np.column_stack([np.ones(20), Z[IDX[i]] - Z[i]]); G = np.linalg.pinv(X.T @ X); PINV.append(((G @ X.T)[0], 1.0 + G[0, 0]))
def nn(yy): return (0.5 * (yy - yy[J]) ** 2).mean()
def ll(yy): return np.mean([(yy[i] - PINV[i][0] @ yy[IDX[i]]) ** 2 / PINV[i][1] for i in range(n)])
print()
print("== FLOOR ESTIMATORS ON ROUGHER SURFACES (real inputs, known noise variance 1.00, 200 replications; ripple = amp*sin(freq*a) added to the five-term fit) ==")
for lab, extra in [("five-term only", 0 * a), ("five-term + fitted tanh(a) term", f6 - f5), ("ripple freq=3 var~0.05", 0.3162 * np.sin(3 * a)),
                   ("ripple freq=3 var~0.10", 0.4472 * np.sin(3 * a)), ("ripple freq=6 var~0.10", 0.4472 * np.sin(6 * a)), ("kink 0.5*|a|", 0.5 * np.abs(a))]:
    f = f5 + extra; ev = ((extra - (X5 @ np.linalg.lstsq(X5, extra, rcond=None)[0])) ** 2).mean()
    g = np.random.default_rng(3); v = np.array([[nn(yy), ll(yy), ((yy - X5 @ np.linalg.lstsq(X5, yy, rcond=None)[0]) ** 2).sum() / (n - 5)] for yy in (f + g.normal(0, 1, n) for _ in range(200))])
    m = v.mean(0); sd = v.std(0, ddof=1)
    print(f"ROUGH {lab}: structure variance not expressible by five-term={ev:.4f} | NN1 mean={m[0]:.4f} (sd {sd[0]:.4f}) | local-linear k=20 mean={m[1]:.4f} (sd {sd[1]:.4f}) | five-term residual variance mean={m[2]:.4f} (sd {sd[2]:.4f}) | residual minus local-linear={m[2]-m[1]:+.4f} sd_of_difference={(v[:,2]-v[:,1]).std(ddof=1):.4f}")
t_nn = nn(y); t_ll = ll(y)
print(f"REAL: NN1={t_nn:.4f} local-linear k=20={t_ll:.4f} five-term residual variance={s2_5:.4f} | residual minus local-linear={s2_5-t_ll:+.4f}")
