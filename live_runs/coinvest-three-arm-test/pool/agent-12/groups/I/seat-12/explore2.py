import numpy as np

P = "<problem>/data/public/train.npz"
d = dict(np.load(P))
known = ~np.isnan(d["loss"])
y = d["loss"][known]


def nz(v, fill=0.0):
    v = np.asarray(v, float).copy()
    v[np.isnan(v)] = fill
    return v


def feats(d):
    f = {}
    rd = d["response_days"].astype(float)
    f["lrd"] = nz(np.log2(rd / 6.0))
    f["rd_miss"] = np.isnan(rd).astype(float)
    f["lsb"] = np.log2(d["syndicate_breadth"] / 2.0)
    q = d["sponsor_prior_quartile"].astype(float)
    f["spq"] = nz((q - 1) / 3.0, 0.5)
    f["first"] = np.isnan(q).astype(float)
    f["lev"] = d["leverage"] - 5.0
    f["prem"] = np.log(d["entry_multiple"] / d["sector_median_multiple"]) / np.log(1.25)
    r = d["management_rollover"].astype(float)
    f["roll"] = nz((r - 34.0) / 10.0)
    f["roll_miss"] = np.isnan(r).astype(float)
    f["ldd"] = -np.log2(d["days_to_decide"] / 15.0)
    f["dfr"] = np.clip((d["deal_to_fund_ratio"] - 0.10) / 0.05, 0, 2)
    f["lgp"] = np.log2(d["gp_commitment"] / 2.07)
    return f


NOTE = {"lrd": 0.405, "rd_miss": -0.431, "lsb": 0.916, "spq": 0.788, "first": -0.357, "lev": 0.405,
        "prem": 0.336, "roll": -0.223, "ldd": 0.336, "dfr": 0.470, "lgp": -0.799}


def fit_logit(X, y, l2=1e-6, prior=None, iters=100):
    n, p = X.shape
    b = np.zeros(p) if prior is None else prior.copy()
    b0 = np.zeros(p) if prior is None else prior
    lam = np.full(p, l2) if np.isscalar(l2) else l2
    for _ in range(iters):
        z = X @ b
        pr = 1 / (1 + np.exp(-z))
        g = X.T @ (pr - y) + lam * (b - b0)
        W = pr * (1 - pr)
        H = (X * W[:, None]).T @ X + np.diag(lam)
        step = np.linalg.solve(H, g)
        b = b - step
        if np.abs(step).max() < 1e-10:
            break
    z = X @ b
    pr = 1 / (1 + np.exp(-z))
    W = pr * (1 - pr)
    H = (X * W[:, None]).T @ X + np.diag(lam)
    se = np.sqrt(np.diag(np.linalg.inv(H)))
    ll = np.sum(y * np.log(pr) + (1 - y) * np.log(1 - pr))
    return b, se, ll, pr


f = feats(d)
names = list(f)
X = np.column_stack([np.ones(known.sum())] + [f[k][known] for k in names])
b, se, ll, pr = fit_logit(X, y)
print("multivariate logit, note features, n=%d, ll=%.2f, brier=%.4f, base brier=%.4f" % (len(y), ll, np.mean((pr - y) ** 2), np.mean((y.mean() - y) ** 2)))
print("%-10s %8s %8s %8s %8s %8s" % ("feat", "coef", "se", "z", "note", "(c-n)/se"))
print("%-10s %8.3f %8.3f" % ("const", b[0], se[0]))
for i, k in enumerate(names):
    print("%-10s %8.3f %8.3f %8.2f %8.3f %8.2f" % (k, b[i + 1], se[i + 1], b[i + 1] / se[i + 1], NOTE.get(k, 0.0), (b[i + 1] - NOTE.get(k, 0.0)) / se[i + 1]))

# each feature alone (univariate logit)
print("\nunivariate logit per feature")
for k in names:
    Xu = np.column_stack([np.ones(known.sum()), f[k][known]])
    if k in ("lrd",):
        Xu = np.column_stack([Xu, f["rd_miss"][known]])
    if k in ("spq",):
        Xu = np.column_stack([Xu, f["first"][known]])
    if k in ("roll",):
        Xu = np.column_stack([Xu, f["roll_miss"][known]])
    bu, su, _, _ = fit_logit(Xu, y)
    print("%-10s %8.3f %8.3f z=%6.2f note=%6.3f" % (k, bu[1], su[1], bu[1] / su[1], NOTE.get(k, 0.0)))

# correlations among note features
print("\ncorrelation matrix of note features (known deals)")
M = np.column_stack([f[k][known] for k in names])
C = np.corrcoef(M.T)
print(" " * 10 + " ".join("%7s" % k[:7] for k in names))
for i, k in enumerate(names):
    print("%-10s" % k + " ".join("%7.2f" % C[i, j] for j in range(len(names))))

# leverage by sector group (N05 sample: industrials 1, consumer discretionary 4, energy 6)
print("\nleverage coefficient by sector (univariate logit within sector)")
for s in range(8):
    m = d["sector"][known] == s
    Xu = np.column_stack([np.ones(m.sum()), f["lev"][known][m]])
    bu, su, _, _ = fit_logit(Xu, y[m], l2=1e-3)
    print("sector %d n=%d lr=%.3f lev coef=%.3f se=%.3f" % (s, m.sum(), y[m].mean(), bu[1], su[1]))
cyc = np.isin(d["sector"][known], [1, 4, 6]).astype(float)
Xi = np.column_stack([X, cyc, cyc * f["lev"][known]])
bi, si, lli, _ = fit_logit(Xi, y)
print("with cyc and cyc*lev: ll=%.2f; lev=%.3f(%.3f) cyc=%.3f(%.3f) cyc*lev=%.3f(%.3f)" % (lli, bi[names.index("lev") + 1], si[names.index("lev") + 1], bi[-2], si[-2], bi[-1], si[-1]))

# deal_to_fund ratio shape
print("\ndeal_to_fund_ratio bins")
r = d["deal_to_fund_ratio"][known]
for lo, hi in [(0, 0.03), (0.03, 0.05), (0.05, 0.075), (0.075, 0.10), (0.10, 0.125), (0.125, 0.15), (0.15, 0.20), (0.20, 0.41)]:
    m = (r >= lo) & (r < hi)
    print("  [%.3f,%.3f) n=%d lr=%.3f" % (lo, hi, m.sum(), y[m].mean() if m.any() else float("nan")))

print("\nsyndicate_breadth values")
sb = d["syndicate_breadth"][known]
for lo, hi in [(1, 1), (2, 2), (3, 3), (4, 4), (5, 6), (7, 9), (10, 20)]:
    m = (sb >= lo) & (sb <= hi)
    print("  [%d,%d] n=%d lr=%.3f" % (lo, hi, m.sum(), y[m].mean()))

print("\nresponse_days bins")
rd = d["response_days"][known]
for lo, hi in [(1, 2), (3, 4), (5, 6), (7, 9), (10, 14), (15, 50)]:
    m = (rd >= lo) & (rd <= hi)
    print("  [%d,%d] n=%d lr=%.3f" % (lo, hi, m.sum(), y[m].mean()))

print("\ngp_commitment bins")
g = d["gp_commitment"][known]
for lo, hi in [(0, 1), (1, 1.5), (1.5, 2), (2, 3), (3, 4.5), (4.5, 20)]:
    m = (g >= lo) & (g < hi)
    print("  [%.1f,%.1f) n=%d lr=%.3f" % (lo, hi, m.sum(), y[m].mean()))
