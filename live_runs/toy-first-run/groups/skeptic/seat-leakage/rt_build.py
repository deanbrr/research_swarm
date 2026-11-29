"""Final red team, leakage lens, champion 0002b20e656a. Offline diagnostics and variant builder; no scores are computed here.
(1) snapshot bytecode vs source, (2) nested form selection: the extra term is chosen inside each training fold only."""
import ast, json, marshal, math, hashlib, random, glob
import numpy as np
RUN = "C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-toy-1"
TRAIN = "C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/toy/data/public/train.json"
CD = RUN + "/candidates/0002b20e656a/"
# ---- 1 bytecode
src = open(CD + "candidate.py", "rb").read()
print(f"[snapshot] candidate.py bytes={len(src)} sha256[:12]={hashlib.sha256(src).hexdigest()[:12]} non-ascii bytes={sum(1 for ch in src if ch > 127)}")
def consts(code, acc):
    for c in code.co_consts:
        if hasattr(c, "co_consts"): consts(c, acc)
        elif isinstance(c, (int, float)) and not isinstance(c, bool): acc.append(float(c))
        elif isinstance(c, tuple): acc.extend(float(x) for x in c if isinstance(x, (int, float)))
    return acc
def names(code, acc):
    acc.update(code.co_names)
    for c in code.co_consts:
        if hasattr(c, "co_consts"): names(c, acc)
    return acc
for p in glob.glob(CD + "__pycache__/*.pyc"):
    code = marshal.loads(open(p, "rb").read()[16:])
    pc = sorted(consts(code, [])); sc = sorted(consts(compile(src, "candidate.py", "exec"), []))
    print(f"[snapshot] pyc numeric constants ({len(pc)}) equal those compiled from candidate.py ({len(sc)}): {pc == sc}; pyc names = {sorted(names(code, set()))}")
# ---- 2 nested selection
rows = json.load(open(TRAIN)); n = len(rows)
a = np.array([r["a"] for r in rows]); b = np.array([r["b"] for r in rows]); c = np.array([r["c"] for r in rows]); y = np.array([r["y"] for r in rows])
# menu: every extra-term the blackboard reports having been tried against the five-term base (M000007, M000079 item 4)
MENU = {
 "none":      (None, None),
 "a^3":       (lambda a, b, c: a ** 3,           "ac ** 3"),
 "sin(a)":    (lambda a, b, c: np.sin(a),        "math.sin(ac)"),
 "tanh(a)":   (lambda a, b, c: np.tanh(a),       "math.tanh(ac)"),
 "tanh(a/2)": (lambda a, b, c: np.tanh(a / 2),   "math.tanh(ac / 2)"),
 "tanh(2a)":  (lambda a, b, c: np.tanh(2 * a),   "math.tanh(2 * ac)"),
 "b^2":       (lambda a, b, c: b * b,            "b * b"),
 "c":         (lambda a, b, c: c,                "c"),
 "|a|":       (lambda a, b, c: np.abs(a),        "abs(ac)"),
}
def design(form, ix, lo, hi):
    aa, bb, cc = a[ix], b[ix], c[ix]
    cols = [np.ones(len(aa)), aa, bb, aa * aa, aa * bb]
    f = MENU[form][0]
    if f is not None: cols.append(f(np.clip(aa, lo, hi), bb, cc))
    return np.column_stack(cols)
def fit(form, ix):
    lo, hi = float(a[ix].min()), float(a[ix].max())
    beta = np.linalg.lstsq(design(form, ix, lo, hi), y[ix], rcond=None)[0]
    return beta, lo, hi
def inner_cv(form, ix, seed):
    r = np.random.default_rng(seed); p = r.permutation(ix); se = 0.0
    for k in range(10):
        te = p[k::10]; tr = np.setdiff1d(p, te)
        beta, lo, hi = fit(form, tr)
        se += float(((y[te] - design(form, te, lo, hi) @ beta) ** 2).sum())
    return se / len(ix)
def write(name, form, beta, lo, hi, doc):
    expr = MENU[form][1]
    extra = f" + B[5] * ({expr})" if expr else ""
    open(name, "w").write(f'"""{doc}"""\nimport math\n\nA_LO, A_HI = {lo!r}, {hi!r}\nB = {[float(v) for v in beta]!r}\n\n\ndef predict(rows):\n    out = []\n    for r in rows:\n        a = float(r["a"]); b = float(r["b"]); c = float(r["c"])\n        ac = min(max(a, A_LO), A_HI)\n        out.append(B[0] + B[1] * a + B[2] * b + B[3] * a * a + B[4] * a * b{extra})\n    return out\n')
perm = np.random.default_rng(20261128).permutation(n)
folds = [sorted(int(i) for i in perm[k::5]) for k in range(5)]
json.dump(folds, open("rt_folds.json", "w"))
for k, te in enumerate(folds):
    tr = np.setdiff1d(np.arange(n), te)
    cv = {f: inner_cv(f, tr, 1000 + k) for f in MENU}
    best = min(cv, key=cv.get)
    print(f"[nested] fold {k}: inner 10-fold CV MSE on the 400 fitting rows: " + " ".join(f"{f}={v:.4f}" for f, v in cv.items()) + f" -> chosen {best}")
    for tag, form in (("nest", best), ("tanh", "tanh(a)"), ("five", "none")):
        beta, lo, hi = fit(form, tr)
        write(f"rt_{tag}{k}.py", form, beta, lo, hi, f"skeptic.leakage red-team variant: form {form} fitted on train rows outside fold {k} only; clip bounds from those rows.")
    lo, hi = float(a[tr].min()), float(a[tr].max())
    print(f"[clip] fold {k}: clip bounds from fitting rows [{lo:.4f}, {hi:.4f}]; held-out rows outside them = {int(((a[te] < lo) | (a[te] > hi)).sum())} of {len(te)}")
