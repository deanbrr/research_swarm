"""Leakage attack on candidate 86b78d962e04. Builds variant candidates and local (non-score) diagnostics."""
import json, sys, importlib.util
import numpy as np
W, TRAIN = sys.argv[1], sys.argv[2]
rows = json.load(open(TRAIN))
A = np.array([r["a"] for r in rows]); B = np.array([r["b"] for r in rows]); Y = np.array([r["y"] for r in rows])
X = np.column_stack([A, B])
spec = importlib.util.spec_from_file_location("orig", W + "/orig.py"); o = importlib.util.module_from_spec(spec); spec.loader.exec_module(o)
S = np.column_stack([o.SA, o.SB])
LS, LIN, RIDGE = 4.0, 1.0, 0.03
def kern(x, s):
    d2 = ((x[:, None, :] - s[None, :, :]) ** 2).sum(-1)
    return np.exp(-d2 / (2 * LS * LS)) + LIN * (x @ s.T)
# map support points to train rows
key = {(round(a, 6), round(b, 6)): i for i, (a, b) in enumerate(X)}
print("distinct (a,b) pairs in train:", len(key), "of", len(X))
print("distinct full (a,b,c) rows:", len({(r['a'], r['b'], r['c']) for r in rows}))
sup = [key.get((round(a, 6), round(b, 6))) for a, b in S]
print("support points matched to train rows:", sum(i is not None for i in sup), "of", len(sup), "distinct:", len(set(sup)))
sup = np.array(sup); held = np.array(sorted(set(range(len(X))) - set(sup.tolist())))
print("non-support train rows:", len(held))
json.dump({"support": [rows[i]["id"] for i in sup], "held": [rows[i]["id"] for i in held]}, open(W + "/partition.json", "w"))
# reproduce the fit
def fit(idx, y):
    s = X[idx]; mu = float(y[idx].mean()); K = kern(s, s)
    al = np.linalg.solve(K + RIDGE * np.eye(len(idx)), y[idx] - mu)
    return s, mu, al, K
s, mu, al, K = fit(sup, Y)
print("refit MU %.10f vs embedded %.10f" % (mu, o.MU))
print("max |refit alpha - embedded ALPHA| = %.3e (max |ALPHA| %.2f)" % (np.abs(al - np.array(o.ALPHA)).max(), np.abs(o.ALPHA).max()))
print("embedded LO/HI equal support min/max:", np.allclose(s.min(0), o.LO), np.allclose(s.max(0), o.HI))
H = K @ np.linalg.inv(K + RIDGE * np.eye(len(sup)))
lev = np.diag(H)
print("hat matrix: trace %.3f, max leverage %.4f, median leverage %.4f, rows with leverage>0.2: %d" % (lev.sum(), lev.max(), np.median(lev), (lev > 0.2).sum()))
# purity / invariance of predict
allrows = [{"a": r["a"], "b": r["b"], "c": r["c"]} for r in rows]
p_batch = np.array(o.predict(allrows)); p_single = np.array([o.predict([r])[0] for r in allrows])
perm = np.random.default_rng(0).permutation(len(rows)); p_perm = np.array(o.predict([allrows[i] for i in perm]))
print("max |batch - one-row-at-a-time prediction| = %.3e" % np.abs(p_batch - p_single).max())
print("max |batch - permuted-batch prediction| = %.3e" % np.abs(p_batch[perm] - p_perm).max())
cr = [{"a": r["a"], "b": r["b"], "c": r["c"] + 1e3} for r in rows]
print("max |prediction change when c is shifted by 1000| = %.3e" % np.abs(p_batch - np.array(o.predict(cr))).max())
ex = [dict(r, y=123.0, id="x") for r in allrows]
print("max |prediction change when rows carry extra y/id keys| = %.3e" % np.abs(p_batch - np.array(o.predict(ex))).max())
# variant writer
def write(name, idx, y, doc):
    s, mu, al, _ = fit(idx, y)
    src = '"""%s"""\nimport numpy as np\nMU = %r\nLS = 4.0\nLIN = 1.0\nLO = %r\nHI = %r\nSA = %r\nSB = %r\nALPHA = %r\n' % (
        doc, mu, s.min(0).tolist(), s.max(0).tolist(), s[:, 0].tolist(), s[:, 1].tolist(), al.tolist())
    src += '''

def predict(rows):
    if not rows:
        return []
    x = np.array([[float(r["a"]), float(r["b"])] for r in rows])
    x = np.clip(x, np.array(LO), np.array(HI))
    s = np.column_stack([np.array(SA), np.array(SB)])
    d2 = ((x[:, None, :] - s[None, :, :]) ** 2).sum(-1)
    k = np.exp(-d2 / (2.0 * LS * LS)) + LIN * (x @ s.T)
    return [float(v) for v in MU + k @ np.array(ALPHA)]
'''
    open(W + "/" + name, "w").write(src)
rng = np.random.default_rng(20261128)
order = rng.permutation(len(X)); folds = [np.sort(order[k::5]) for k in range(5)]
json.dump({"fold%d" % k: [rows[i]["id"] for i in f] for k, f in enumerate(folds)}, open(W + "/folds.json", "w"))
for k, f in enumerate(folds):
    idx = np.array(sorted(set(range(len(X))) - set(f.tolist())))
    write("fold%d.py" % k, idx, Y, "skeptic.leakage variant: same kernel ridge config, fitted on 400 rows with fold %d (100 rows) left out." % k)
for j in range(2):
    ys = Y.copy(); ys[sup] = rng.permutation(Y[sup])
    write("shuf%d.py" % j, sup, ys, "skeptic.leakage placebo: same config and same 400 support rows, y permuted among them before fitting (seed draw %d)." % j)
print("wrote fold0..4.py, shuf0..1.py")
