"""Leakage checks on candidate 0002b20e656a (target of M000018). Offline diagnostics, no scores."""
import ast, json, math, random, importlib.util, sys
import numpy as np
RUN = "C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-toy-1"
TRAIN = "C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/toy/data/public/train.json"
CAND = RUN + "/candidates/0002b20e656a/candidate.py"
src = open(CAND).read()
tree = ast.parse(src)
imports = sorted({n.names[0].name for n in ast.walk(tree) if isinstance(n, ast.Import)} | {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)})
keys = sorted({n.slice.value for n in ast.walk(tree) if isinstance(n, ast.Subscript) and isinstance(n.slice, ast.Constant)})
calls = sorted({ast.unparse(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)})
print(f"[code] imports={imports} row_keys_read={keys} calls={calls}")
spec = importlib.util.spec_from_file_location("cand", CAND); cand = importlib.util.module_from_spec(spec); spec.loader.exec_module(cand)
rows = json.load(open(TRAIN)); n = len(rows)
X = [{"a": r["a"], "b": r["b"], "c": r["c"]} for r in rows]
y = np.array([r["y"] for r in rows]); a = np.array([r["a"] for r in rows]); b = np.array([r["b"] for r in rows])
base = cand.predict(X)
# 1 batch independence
solo = [cand.predict([r])[0] for r in X]
print(f"[invariance] max|batch - single-row| over {n} rows = {max(abs(p-q) for p,q in zip(base,solo)):.3e}")
rng = random.Random(7); perm = list(range(n)); rng.shuffle(perm)
sh = cand.predict([X[i] for i in perm])
print(f"[invariance] max|pred - pred under row shuffle| = {max(abs(sh[k]-base[i]) for k,i in enumerate(perm)):.3e}")
# perturb all rows after index t; outputs up to t must not move
for t in (50, 250, 450):
    Z = [dict(r) for r in X]
    for r in Z[t:]:
        r["a"] = rng.gauss(0, 5); r["b"] = rng.gauss(0, 5); r["c"] = rng.gauss(0, 5)
    p = cand.predict(Z)
    print(f"[invariance] rows >= {t} replaced by noise: max change in outputs of rows < {t} = {max(abs(p[i]-base[i]) for i in range(t)):.3e}")
# 2 c, id, y are not used
Z = [dict(r, c=rng.gauss(0, 100)) for r in X]
print(f"[inputs] c replaced by noise: max change = {max(abs(p-q) for p,q in zip(cand.predict(Z),base)):.3e}")
Z = [dict(r, y=rows[i]["y"], id=rows[i]["id"]) for i, r in enumerate(X)]
print(f"[inputs] true y and id added to every row: max change = {max(abs(p-q) for p,q in zip(cand.predict(Z),base)):.3e}")
# 3 constants are reproducible from train.json alone
print(f"[constants] train range of a = [{a.min():.4f}, {a.max():.4f}]  candidate clip = [{cand.A_LO}, {cand.A_HI}]")
D = np.column_stack([np.ones(n), a, b, a*a, a*b, np.tanh(a)])
beta = np.linalg.lstsq(D, y, rcond=None)[0]
hard = np.array([0.000795, 2.740128, -0.777365, 0.302787, 0.904555, -1.175607])
print("[constants] OLS refit on train.json: " + " ".join(f"{v:+.6f}" for v in beta))
print("[constants] hard-coded in candidate:  " + " ".join(f"{v:+.6f}" for v in hard))
print(f"[constants] max|refit - hard-coded| = {np.abs(beta-hard).max():.2e}")
print(f"[constants] number of numeric literals in predict body besides these 6 and the 2 clip bounds: {len([n_ for n_ in ast.walk(tree) if isinstance(n_, ast.Constant) and isinstance(n_.value,(int,float))]) - 8}")
# 4 duplicates / id-order structure in the public file
t3 = [(r["a"], r["b"], r["c"]) for r in rows]; t2 = [(r["a"], r["b"]) for r in rows]
print(f"[duplicates] exact duplicate (a,b,c) rows = {n-len(set(t3))}; duplicate (a,b) = {n-len(set(t2))}; duplicate y values = {n-len(set(y.tolist()))}")
r6 = [(round(r['a'],2), round(r['b'],2)) for r in rows]
print(f"[duplicates] (a,b) pairs equal after rounding to 2 dp = {n-len(set(r6))}")
res = y - np.array(base); idx = np.arange(n)
print(f"[order] corr(row index, residual) = {np.corrcoef(idx,res)[0,1]:+.4f}; lag-1 autocorr of residual in file order = {np.corrcoef(res[:-1],res[1:])[0,1]:+.4f}; corr(row index, y) = {np.corrcoef(idx,y)[0,1]:+.4f}  (2/sqrt(n) = {2/math.sqrt(n):.4f})")
print(f"[order] ids are train-0000..train-{n-1:04d} in file order: {all(r['id']==f'train-{i:04d}' for i,r in enumerate(rows))}")
c = np.array([r["c"] for r in rows])
print(f"[unused input] corr(c, residual) = {np.corrcoef(c,res)[0,1]:+.4f}; corr(c, y) = {np.corrcoef(c,y)[0,1]:+.4f}")
# 5 write variants for evaluator scoring
def write(name, bt, lo, hi, doc):
    open(name, "w").write(f'"""{doc}"""\nimport math\n\nA_LO, A_HI = {lo!r}, {hi!r}\nB = {[float(v) for v in bt]!r}\n\n\ndef predict(rows):\n    out = []\n    for r in rows:\n        a = float(r["a"]); b = float(r["b"])\n        ac = min(max(a, A_LO), A_HI)\n        out.append(B[0] + B[1] * a + B[2] * b + B[3] * a * a + B[4] * a * b + B[5] * math.tanh(ac))\n    return out\n')
def fit(ix, yy):
    return np.linalg.lstsq(D[ix], yy, rcond=None)[0]
h1 = idx < 250; h2 = ~h1
write("v_fit_first_half.py", fit(h1, y[h1]), float(a[h1].min()), float(a[h1].max()), "Same pipeline fitted only on train rows 0-249 (skeptic.leakage variant).")
write("v_fit_second_half.py", fit(h2, y[h2]), float(a[h2].min()), float(a[h2].max()), "Same pipeline fitted only on train rows 250-499 (skeptic.leakage variant).")
ev = idx % 2 == 0
write("v_fit_even.py", fit(ev, y[ev]), float(a[ev].min()), float(a[ev].max()), "Same pipeline fitted only on even-index train rows (skeptic.leakage variant).")
write("v_fit_odd.py", fit(~ev, y[~ev]), float(a[~ev].min()), float(a[~ev].max()), "Same pipeline fitted only on odd-index train rows (skeptic.leakage variant).")
ys = y.copy(); np.random.default_rng(20261128).shuffle(ys)
bs = fit(idx >= 0, ys)
write("v_target_shuffle.py", bs, float(a.min()), float(a.max()), "Same pipeline fitted on train.json with y permuted (seed 20261128): target-shuffle test (skeptic.leakage variant).")
print("[shuffle] coefficients of the pipeline refit on permuted y: " + " ".join(f"{v:+.4f}" for v in bs))
print(f"[reference] train mean of y = {y.mean():+.6f}; train variance of y (population) = {y.var():.6f}")
