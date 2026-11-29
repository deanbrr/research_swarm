# /// script
# dependencies = ["numpy"]
# ///
# Red team: are a*b and a^2 carried by corner/tail rows? Offline diagnostics + per-row evaluator unit scores.
import json, sys
import numpy as np
R = json.load(open(sys.argv[1])); n = len(R)
ids = [r["id"] for r in R]
a, b, y = (np.array([r[k] for r in R], float) for k in "aby")
def load(p):
    d = json.load(open(p)); print("series keys %s: %s" % (p[-12:], [(k, type(v).__name__) for k, v in d.items()]))
    vk = [k for k, v in d.items() if k != "unit_ids" and isinstance(v, list) and len(v) == len(d["unit_ids"])][0]
    m = dict(zip(d["unit_ids"], d[vk])); return np.array([m[i] for i in ids], float), vk
u5, k5 = load(sys.argv[2]); ul, kl = load(sys.argv[3])
print("unit field used: %s / %s ; mean five=%.4f mean linear=%.4f" % (k5, kl, u5.mean(), ul.mean()))
X = np.column_stack([np.ones(n), a, b, a*a, a*b])
def ols(m):
    w, *_ = np.linalg.lstsq(X[m], y[m], rcond=None); r = y[m] - X[m] @ w
    se = np.sqrt(np.diag(r @ r / (m.sum() - 5) * np.linalg.inv(X[m].T @ X[m]))); return w, se
tail = (abs(a) > 2) | (abs(b) > 2); core = ~tail; corner = (abs(a) > 2) & (abs(b) > 1)
print("\n== REFIT WITHOUT ROWS |a|>2 OR |b|>2 ==")
for nm, m in [("all rows", np.ones(n, bool)), ("core only (|a|<=2 and |b|<=2)", core)]:
    w, se = ols(m)
    print("fit=%-30s n=%3d const=%+.4f(se %.4f) a=%+.4f(se %.4f) b=%+.4f(se %.4f) a^2=%+.4f(se %.4f) a*b=%+.4f(se %.4f)" % ((nm, m.sum()) + tuple(v for p in zip(w, se) for v in p)))
wc, _ = ols(core); wa, _ = ols(np.ones(n, bool))
Xl = X[:, :3]; wl, *_ = np.linalg.lstsq(Xl[core], y[core], rcond=None)
print("tail rows (n=%d) predicted by core-only fits, never fitted to them: five-term mse=%.4f linear mse=%.4f ; same rows under all-row five-term fit mse=%.4f" % (tail.sum(), ((y[tail] - X[tail] @ wc) ** 2).mean(), ((y[tail] - Xl[tail] @ wl) ** 2).mean(), ((y[tail] - X[tail] @ wa) ** 2).mean()))
print("\n== PER-ROW DEV SQUARED ERROR FROM EVALUATOR UNIT FILES (five-term eval vs linear eval) ==")
sign = -1.0 if u5.mean() < 0 else 1.0
e5, el = sign * u5, sign * ul
g = el - e5
for nm, m in [("all", np.ones(n, bool)), ("core |a|<=2 and |b|<=2", core), ("tail |a|>2 or |b|>2", tail), ("corner |a|>2 and |b|>1", corner), ("inner |a|<=1 and |b|<=1", (abs(a) <= 1) & (abs(b) <= 1))]:
    print("region=%-26s n=%3d mse_linear=%.4f mse_five=%.4f gain=%.4f share_of_total_gain=%.3f" % (nm, m.sum(), el[m].mean(), e5[m].mean(), g[m].mean(), g[m].sum() / g.sum()))
