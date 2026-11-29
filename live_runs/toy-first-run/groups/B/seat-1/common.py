import json, numpy as np
DATA = "C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/toy/data/public/train.json"
SEED = 20261128
def load():
    r = json.load(open(DATA))
    X = np.array([[d["a"], d["b"], d["c"]] for d in r]); y = np.array([d["y"] for d in r])
    p = np.random.default_rng(SEED).permutation(len(y))
    return X, y, p[:400], p[400:]
def kern(A, B, ls, lin):
    d2 = ((A[:, None, :] - B[None, :, :]) ** 2).sum(-1)
    K = np.exp(-d2 / (2 * ls * ls))
    if lin: K = K + lin * (A @ B.T)
    return K
def fit(X, y, ls, lam, lin):
    mu = y.mean()
    K = kern(X, X, ls, lin)
    return mu, np.linalg.solve(K + lam * np.eye(len(y)), y - mu)
def pred(Xtr, mu, al, Xte, ls, lin):
    return mu + kern(Xte, Xtr, ls, lin) @ al
def folds(n, k=5, seed=1):
    p = np.random.default_rng(seed).permutation(n)
    return [p[i::k] for i in range(k)]
def cv_krr(X, y, ls, lam, lin, fs):
    e = np.empty(len(y))
    for f in fs:
        tr = np.setdiff1d(np.arange(len(y)), f)
        mu, al = fit(X[tr], y[tr], ls, lam, lin)
        e[f] = (y[f] - pred(X[tr], mu, al, X[f], ls, lin)) ** 2
    return e
def cv_ols(F, y, fs):
    e = np.empty(len(y))
    for f in fs:
        tr = np.setdiff1d(np.arange(len(y)), f)
        w = np.linalg.lstsq(F[tr], y[tr], rcond=None)[0]
        e[f] = (y[f] - F[f] @ w) ** 2
    return e
GRID_LS = [0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
GRID_LAM = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0]
GRID_LIN = [0.0, 1.0]
def tune(X, y, cols, fs):
    """5-fold CV over the grid. One eigendecomposition per (lin, ls, fold) serves every lambda."""
    Xc = X[:, cols]; n = len(y); out = []
    for lin in GRID_LIN:
        for ls in GRID_LS:
            E = {lam: np.empty(n) for lam in GRID_LAM}
            for f in fs:
                tr = np.setdiff1d(np.arange(n), f)
                mu = y[tr].mean()
                w, V = np.linalg.eigh(kern(Xc[tr], Xc[tr], ls, lin))
                Kte = kern(Xc[f], Xc[tr], ls, lin); z = V.T @ (y[tr] - mu)
                for lam in GRID_LAM:
                    E[lam][f] = (y[f] - mu - Kte @ (V @ (z / (w + lam)))) ** 2
            for lam in GRID_LAM:
                e = E[lam]; out.append((e.mean(), e.std(ddof=1) / np.sqrt(n), ls, lam, lin))
    return sorted(out)
