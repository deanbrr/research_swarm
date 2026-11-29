# /// script
# dependencies = ["numpy"]
# ///
# r1e2 X3: lack-of-fit statistic T = (OLS residual variance of a model) - (model-free local-linear floor on (a,b)),
# with its null distribution simulated under "the model is the truth" on the real inputs. Also emits the blend candidate.
import json, sys
import numpy as np
R = json.load(open(sys.argv[1])); n = len(R)
a, b, c, y = (np.array([r[k] for r in R], float) for k in "abcy")
one = np.ones(n)
MODELS = {"linear 1,a,b": np.column_stack([one, a, b]),
          "five-term 1,a,b,a^2,ab": np.column_stack([one, a, b, a*a, a*b]),
          "five-term + tanh(a)": np.column_stack([one, a, b, a*a, a*b, np.tanh(a)]),
          "five-term + tanh(a) + a^3": np.column_stack([one, a, b, a*a, a*b, np.tanh(a), a**3])}
Z = np.column_stack([a, b]); Z = (Z - Z.mean(0)) / Z.std(0)
D = ((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1); np.fill_diagonal(D, np.inf)
def make_ll(k):
    IDX = np.argsort(D, 1)[:, :k]; W = np.zeros((n, n)); den = np.empty(n)
    for i in range(n):
        X = np.column_stack([np.ones(k), Z[IDX[i]] - Z[i]]); G = np.linalg.pinv(X.T @ X)
        W[i, IDX[i]] = (G @ X.T)[0]; den[i] = 1.0 + G[0, 0]
    return lambda yy: (((yy - W @ yy) ** 2) / den).mean()
REPS = 1000
print(f"== LACK-OF-FIT: T = residual variance (RSS/(n-p)) minus local-linear leave-one-out floor on (a,b); null by simulation under the fitted model, {REPS} reps, n={n} ==")
for k in (20, 40):
    ll = make_ll(k); fl = ll(y)
    for nm, X in MODELS.items():
        p = X.shape[1]; Hm = X @ np.linalg.pinv(X); f = Hm @ y; s2 = ((y - f) ** 2).sum() / (n - p)
        g = np.random.default_rng(11); t = np.empty(REPS)
        for r in range(REPS):
            yy = f + g.normal(0, np.sqrt(s2), n); t[r] = ((yy - Hm @ yy) ** 2).sum() / (n - p) - ll(yy)
        T = s2 - fl
        print(f"LOF k={k} model={nm} p={p}: residual_variance={s2:.4f} floor={fl:.4f} T={T:+.4f} | null mean={t.mean():+.4f} sd={t.std(ddof=1):.4f} | z={(T-t.mean())/t.std(ddof=1):+.2f} | P(null T >= observed)={(t >= T).mean():.4f}")
