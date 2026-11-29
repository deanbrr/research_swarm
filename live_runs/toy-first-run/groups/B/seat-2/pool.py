# /// script
# dependencies = ["numpy"]
# ///
# r1e2 X1: pooled out-of-fold comparison on all 500 rows, same folds for every model (fit diagnostics, not scores).
# OLS five-term, six-term quadratic, five-term + tanh(a) (group A form), kernel ridge on (a,b) (B.1 form) by lengthscale.
import json, sys
import numpy as np
R = json.load(open(sys.argv[1])); n = len(R)
a, b, c, y = (np.array([r[k] for r in R], float) for k in "abcy")
one = np.ones(n)
OLS = {"five-term 1,a,b,a^2,ab": np.column_stack([one, a, b, a*a, a*b]),
       "quadratic(a,b) 6 terms": np.column_stack([one, a, b, a*a, a*b, b*b]),
       "five-term + tanh(a)": np.column_stack([one, a, b, a*a, a*b, np.tanh(a)])}
X2 = np.column_stack([a, b])
def kern(A, B, ls, lin=1.0):
    d2 = ((A[:, None, :] - B[None, :, :]) ** 2).sum(-1)
    return np.exp(-d2 / (2 * ls * ls)) + lin * (A @ B.T)
KRR = [(1.0, 0.03), (2.0, 0.03), (4.0, 0.03), (6.0, 0.03), (4.0, 0.3), (1.0, 1.0), (0.5, 0.3)]
REP = 20
def krr_fit_pred(tr, te, ls, lam):
    mu = y[tr].mean(); K = kern(X2[tr], X2[tr], ls)
    al = np.linalg.solve(K + lam * np.eye(len(tr)), y[tr] - mu)
    return mu + kern(X2[te], X2[tr], ls) @ al
print(f"== POOLED OUT-OF-FOLD COMPARISON: n={n}, 10-fold, {REP} random partitions (seeds 0..{REP-1}), same folds for all models ==")
ins = {}; dof = {}
for nm, X in OLS.items():
    H = X @ np.linalg.pinv(X); ins[nm] = ((y - H @ y) ** 2).mean(); dof[nm] = float(np.trace(H))
allidx = np.arange(n)
for ls, lam in KRR:
    nm = f"KRR(a,b) ls={ls} lam={lam} lin=1"
    K = kern(X2, X2, ls); S = K @ np.linalg.inv(K + lam * np.eye(n))
    C = np.eye(n) - np.ones((n, n)) / n
    ins[nm] = ((y - y.mean() - S @ (y - y.mean())) ** 2).mean(); dof[nm] = float(np.trace(S @ C)) + 1.0
names = list(ins)
E = {nm: np.zeros((REP, n)) for nm in names}; P = {nm: np.zeros((REP, n)) for nm in names}
for s in range(REP):
    fold = np.random.default_rng(s).permutation(n) % 10
    for k in range(10):
        te = np.where(fold == k)[0]; tr = np.where(fold != k)[0]
        for nm, X in OLS.items():
            w = np.linalg.lstsq(X[tr], y[tr], rcond=None)[0]; P[nm][s, te] = X[te] @ w
        for ls, lam in KRR:
            P[f"KRR(a,b) ls={ls} lam={lam} lin=1"][s, te] = krr_fit_pred(tr, te, ls, lam)
for nm in names: E[nm] = (y[None, :] - P[nm]) ** 2
print("model | effective_dof | insample_mse | oof_mse_mean | sd_over_partitions | optimism=oof-insample | 2*dof*insample/(n-dof)")
for nm in names:
    m = E[nm].mean(1)
    print(f"POOL {nm} | dof={dof[nm]:.2f} | insample={ins[nm]:.4f} | oof={m.mean():.4f} | sd={m.std(ddof=1):.4f} | optimism={m.mean()-ins[nm]:+.4f} | theory={2*dof[nm]*ins[nm]/(n-dof[nm]):.4f}")
print()
print("== PAIRED OUT-OF-FOLD DIFFERENCES (first minus second; negative = first is better); row_se = se over rows of the partition-averaged per-row difference ==")
def paired(x, z):
    d = (E[x] - E[z]); pm = d.mean(1); r = d.mean(0)
    wins = int((pm < 0).sum())
    print(f"PAIR {x} minus {z}: diff={pm.mean():+.4f} | sd_over_partitions={pm.std(ddof=1):.4f} | row_se={r.std(ddof=1)/np.sqrt(n):.4f} | first better in {wins}/{REP} partitions")
k4 = "KRR(a,b) ls=4.0 lam=0.03 lin=1"; f5 = "five-term 1,a,b,a^2,ab"; q6 = "quadratic(a,b) 6 terms"; t6 = "five-term + tanh(a)"
paired(k4, f5); paired(k4, q6); paired(t6, f5); paired(k4, t6); paired("KRR(a,b) ls=2.0 lam=0.03 lin=1", t6); paired("KRR(a,b) ls=1.0 lam=1.0 lin=1", t6)
# blend of the two routes
Pb = 0.5 * (P[k4] + P[t6]); Eb = (y[None, :] - Pb) ** 2
E["blend 0.5*KRR(ls=4)+0.5*tanh-six-term"] = Eb
print(f"POOL blend 0.5*KRR(ls=4)+0.5*tanh-six-term | oof={Eb.mean():.4f} | sd={Eb.mean(1).std(ddof=1):.4f}")
paired("blend 0.5*KRR(ls=4)+0.5*tanh-six-term", t6)
print()
print("== WHERE: partition-averaged out-of-fold MSE by region of a ==")
for lab, m in [("|a|<=1", abs(a) <= 1), ("1<|a|<=2", (abs(a) > 1) & (abs(a) <= 2)), ("|a|>2", abs(a) > 2)]:
    print(f"REGION {lab} rows={int(m.sum())}: five-term={E[f5][:, m].mean():.4f} tanh-six-term={E[t6][:, m].mean():.4f} KRR(ls=4)={E[k4][:, m].mean():.4f} KRR(ls=2)={E['KRR(a,b) ls=2.0 lam=0.03 lin=1'][:, m].mean():.4f}")
