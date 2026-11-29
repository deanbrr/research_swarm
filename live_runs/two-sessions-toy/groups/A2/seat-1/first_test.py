import json, numpy as np
D = json.load(open(r"C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/toy/data/public/train.json"))
X = np.array([[r["a"], r["b"], r["c"]] for r in D]); y = np.array([r["y"] for r in D]); n = len(y)
print("n", n, "var(y) %.4f" % y.var(), "mean(y) %.4f" % y.mean())
print("input mean", X.mean(0).round(3), "sd", X.std(0).round(3))
print("corr(y, a/b/c)", [round(float(np.corrcoef(X[:, j], y)[0, 1]), 3) for j in range(3)])
Z = (X - X.mean(0)) / X.std(0)
def floor(Zs, label):
    d = ((Zs[:, None, :] - Zs[None, :, :]) ** 2).sum(-1); np.fill_diagonal(d, np.inf)
    o = np.argsort(d, 1)
    for k in range(3):
        j = o[:, k]; h = 0.5 * (y - y[j]) ** 2
        print("noise floor %s neighbour %d: %.4f (se %.4f) mean dist %.3f" % (label, k + 1, h.mean(), h.std() / np.sqrt(n), np.sqrt(d[np.arange(n), j]).mean()))
floor(Z, "abc")
for cols, lab in [([0, 1], "ab"), ([0, 2], "ac"), ([1, 2], "bc"), ([0], "a"), ([1], "b"), ([2], "c")]:
    floor(Z[:, cols], lab)
def feats(X, kind):
    c = [np.ones(len(X))]
    if kind >= 1: c += [X[:, j] for j in range(3)]
    if kind >= 2: c += [X[:, i] * X[:, j] for i in range(3) for j in range(i, 3)]
    return np.column_stack(c)
for kind, lab in [(0, "mean"), (1, "linear OLS"), (2, "quadratic OLS")]:
    res = []
    for seed in range(5):
        p = np.random.RandomState(seed).permutation(n); e = np.zeros(n)
        for f in range(5):
            te = p[f::5]; tr = np.setdiff1d(p, te)
            w = np.linalg.lstsq(feats(X[tr], kind), y[tr], rcond=None)[0]
            e[te] = y[te] - feats(X[te], kind) @ w
        res.append((e ** 2).mean())
    print("5-fold CV MSE %s: %.4f (sd over 5 shuffles %.4f)" % (lab, np.mean(res), np.std(res)))
w = np.linalg.lstsq(feats(X, 2), y, rcond=None)[0]
print("quadratic coefs [1,a,b,c,aa,ab,ac,bb,bc,cc]:", w.round(3))
w1 = np.linalg.lstsq(feats(X, 1), y, rcond=None)[0]; print("linear coefs [1,a,b,c]:", w1.round(3))
