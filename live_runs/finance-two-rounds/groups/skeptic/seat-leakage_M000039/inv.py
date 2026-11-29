import sys, numpy as np
sys.path.insert(0, sys.argv[2])
import cand_orig as c
d = np.load(sys.argv[1])
F = d["features"].astype(float); Rr = d["fwd_returns"].astype(float)
T = F.shape[0]
rng = np.random.default_rng(0)
# 1. online outputs with truncated history (as the evaluator calls it)
W = np.array([c.positions(F[:t+1], Rr[:t]) for t in range(T)])
# 2. future perturbation: replace all data after day t0 with noise, recompute outputs up to t0
worst = 0.0
for t0 in (0, 1, 10, 48, 49, 50, 300, 749, 1200, 1498):
    F2 = F.copy(); R2 = Rr.copy()
    F2[t0+1:] = rng.normal(size=F2[t0+1:].shape) * 5; R2[t0:] = rng.normal(size=R2[t0:].shape)
    W2 = np.array([c.positions(F2[:t+1], R2[:t]) for t in range(t0+1)])
    worst = max(worst, np.abs(W2 - W[:t0+1]).max())
print("future-perturbation: max |w_perturbed - w_original| over outputs up to t0, 10 cut days: %.3e" % worst)
# 3. returns_hist ignored: scramble all returns
W3 = np.array([c.positions(F[:t+1], rng.normal(size=(t, 40))) for t in range(0, T, 7)])
print("returns scrambled: max |dw| = %.3e" % np.abs(W3 - W[::7]).max())
# 4. dependence window: perturb features older than K days before t
mx = 0.0
for t in (60, 400, 1499):
    F4 = F[:t+1].copy(); F4[:t+1-c.K] = rng.normal(size=F4[:t+1-c.K].shape) * 5
    mx = max(mx, np.abs(c.positions(F4, Rr[:t]) - W[t]).max())
print("history older than K=%d days perturbed: max |dw| = %.3e" % (c.K, mx))
# 5. truncation K vs full recursion from day 0
import copy
K0 = c.K; c.K = 10**9
Wf = np.array([c.positions(F[:t+1], Rr[:t]) for t in range(0, T, 13)]); c.K = K0
print("K=49 window vs full-history recursion: max |dw| = %.3e" % np.abs(Wf - W[::13]).max())
# 6. no module state: call order reversed gives same outputs
Wr = np.array([c.positions(F[:t+1], Rr[:t]) for t in range(T-1, -1, -97)])
print("reverse call order: max |dw| = %.3e" % np.abs(Wr - W[::-1][::97]).max())
# 7. data-level check: IC of the candidate's score and of f01/f03 with returns at leads/lags (label is h=0)
def ic(x, h):
    v = []
    for t in range(max(0, -h), T - max(0, h)):
        a = np.argsort(np.argsort(x[t])); b = np.argsort(np.argsort(Rr[t + h]))
        v.append(np.corrcoef(a, b)[0, 1])
    v = np.array(v); return v.mean(), v.mean() / v.std() * np.sqrt(len(v))
S = c._score(F)
for nm, x in (("R2score", S), ("f01", F[:, :, 1]), ("f03", F[:, :, 3])):
    print("IC %s vs fwd_returns[t+h]: " % nm + "  ".join("h=%+d %.4f" % (h, ic(x, h)[0]) for h in (-5, -2, -1, 0, 1, 2, 5)))
# 8. is today's feature row explained by the unknown label beyond what past realised returns explain?
#    regress feature change f[t]-f[t-1] cross-sectionally on fwd_returns[t-1] (known) and fwd_returns[t] (unknown label)
for k in (1, 3):
    dx = F[1:, :, k] - F[:-1, :, k]
    dx = dx - dx.mean(1, keepdims=True)
    known = Rr[:-1] - Rr[:-1].mean(1, keepdims=True); lab = Rr[1:] - Rr[1:].mean(1, keepdims=True)
    ck = np.array([np.corrcoef(dx[t], known[t])[0, 1] for t in range(T - 1)])
    cl = np.array([np.corrcoef(dx[t], lab[t])[0, 1] for t in range(T - 1)])
    print("f%02d daily change vs realised return (known): mean corr %.4f t=%.1f ; vs label (unknown): mean corr %.4f t=%.1f" % (k, ck.mean(), ck.mean()/ck.std()*np.sqrt(T-1), cl.mean(), cl.mean()/cl.std()*np.sqrt(T-1)))
