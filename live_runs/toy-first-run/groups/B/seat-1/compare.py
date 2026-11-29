import numpy as np, sys, json
sys.path.insert(0, "C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-toy-1/groups/B/seat-1")
from common import DATA, kern, fit, pred
r = json.load(open(DATA))
X = np.array([[d["a"], d["b"]] for d in r]); y0 = np.array([d["y"] for d in r]); n = len(y0)
a, b = X[:, 0], X[:, 1]; one = np.ones(n)
KS = [3, 4, 5, 6]
def rcs(x, knots):
    """restricted cubic spline basis (linear beyond the outer knots), without intercept: x plus K-2 curved terms"""
    k = np.asarray(knots); K = len(k); p = lambda u: np.maximum(u, 0.0) ** 3
    cols = [x]
    for j in range(K - 2):
        cols.append((p(x - k[j]) - p(x - k[K-2]) * (k[K-1] - k[j]) / (k[K-1] - k[K-2])
                     + p(x - k[K-1]) * (k[K-2] - k[j]) / (k[K-1] - k[K-2])) / (k[K-1] - k[0]) ** 2)
    return np.c_[tuple(cols)]
def knots_for(x, K):
    return np.quantile(x, np.linspace(0.05, 0.95, K))
def F_five(i, tr): return np.c_[one, a, b, a*a, a*b][i]
def F_tanh(i, tr): return np.c_[one, a, b, a*a, a*b, np.tanh(a)][i]
def F_cub(i, tr): return np.c_[one, a, b, a*a, a*b, a**3][i]
def F_spl(K, vary):
    def F(i, tr):
        S = rcs(a[i], knots_for(a[tr], K))
        return np.c_[np.ones(len(i)), S, b[i][:, None] * S, b[i]] if vary else np.c_[np.ones(len(i)), S, b[i], a[i] * b[i]]
    return F
def ols_pred(F, tr, te, y):
    w = np.linalg.lstsq(F(tr, tr), y[tr], rcond=None)[0]; return F(te, tr) @ w
def inner_pick(vary, tr, y, seed):
    p = np.random.default_rng(seed).permutation(tr); best = None
    for K in KS:
        s = 0.0
        for j in range(5):
            te = p[j::5]; t2 = np.setdiff1d(tr, te)
            s += ((y[te] - ols_pred(F_spl(K, vary), t2, te, y)) ** 2).sum()
        if best is None or s < best[0]: best = (s, K)
    return best[1]
def run(y, reps, tag):
    names = ["five", "five+tanh", "five+a^3", "KRR(ab) ls4 lam.03 lin1", "spline f(a)+b+ab [K by inner CV]", "spline f(a)+b*g(a) [K by inner CV]"]
    E = {m: np.zeros(n) for m in names}; picks = {4: [], 5: []}
    for rep in range(reps):
        p = np.random.default_rng(1000 + rep).permutation(n)
        for j in range(10):
            te = p[j::10]; tr = np.setdiff1d(np.arange(n), te)
            E[names[0]][te] += (y[te] - ols_pred(F_five, tr, te, y)) ** 2
            E[names[1]][te] += (y[te] - ols_pred(F_tanh, tr, te, y)) ** 2
            E[names[2]][te] += (y[te] - ols_pred(F_cub, tr, te, y)) ** 2
            mu, al = fit(X[tr], y[tr], 4.0, 0.03, 1.0)
            E[names[3]][te] += (y[te] - pred(X[tr], mu, al, X[te], 4.0, 1.0)) ** 2
            for idx, vary in [(4, False), (5, True)]:
                K = inner_pick(vary, tr, y, 7 * rep + j); picks[idx].append(K)
                E[names[idx]][te] += (y[te] - ols_pred(F_spl(K, vary), tr, te, y)) ** 2
    for m in names: E[m] /= reps
    print(f"== {tag}: n={n} var(y)={y.var():.4f}, {reps} repeats of 10-fold, per-row squared error averaged over repeats")
    for m in names:
        print(f"{tag} OOF [{m}]: mse={E[m].mean():.4f} se_rows={E[m].std(ddof=1)/np.sqrt(n):.4f}")
    for idx in (4, 5):
        print(f"{tag} PICKS [{names[idx]}]: " + " ".join(f"K={K}:{picks[idx].count(K)}" for K in KS))
    def paired(x, z):
        d = E[x] - E[z]; t = np.abs(a) > 2
        print(f"{tag} PAIRED [{x}] minus [{z}]: diff={d.mean():+.4f} se_rows={d.std(ddof=1)/np.sqrt(n):.4f} | |a|<=2: {d[~t].mean():+.4f} (n={(~t).sum()}) |a|>2: {d[t].mean():+.4f} (n={t.sum()})")
    return paired, names
paired, N = run(y0, 20, "REAL")
for x, z in [(N[1], N[0]), (N[4], N[0]), (N[4], N[1]), (N[3], N[0]), (N[3], N[1]), (N[5], N[4]), (N[2], N[1])]: paired(x, z)
ys = y0[np.random.default_rng(99).permutation(n)]
run(ys, 2, "SHUFFLED-Y")
