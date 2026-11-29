# /// script
# dependencies = ["numpy"]
# ///
import json, sys, importlib.util, random
import numpy as np
train, cand, out = sys.argv[1], sys.argv[2], sys.argv[3]
D = json.load(open(train))
ids = [d["id"] for d in D]
print("rows", len(D), "unique ids", len(set(ids)), "unique (a,b,c)", len({(d["a"],d["b"],d["c"]) for d in D}))
print("keys", sorted(D[0].keys()))
def X(rows): return np.array([[1, r["a"], r["b"], r["a"]*r["b"], r["a"]**2] for r in rows])
y = np.array([d["y"] for d in D])
def fit(rows, yy): return np.linalg.lstsq(X(rows), yy, rcond=None)[0]
k = fit(D, y)
print("full-train OLS coefs   ", " ".join(f"{v:.6f}" for v in k))
print("candidate constants     0.005765 2.044261 -0.779693 0.899875 0.297825")
print("max abs coef difference", f"{np.max(np.abs(k-np.array([0.005765,2.044261,-0.779693,0.899875,0.297825]))):.2e}")
k1 = fit(D[:250], y[:250]); k2 = fit(D[250:], y[250:])
print("first-half OLS coefs   ", " ".join(f"{v:.6f}" for v in k1))
print("second-half OLS coefs  ", " ".join(f"{v:.6f}" for v in k2))
tmpl = '''"""Skeptic variant: same four-term formula, constants fitted on {what} only."""


def predict(rows):
    out = []
    for r in rows:
        a = r["a"]
        b = r["b"]
        out.append({0:.6f} + {1:.6f} * a + {2:.6f} * b + {3:.6f} * a * b + {4:.6f} * a * a)
    return out
'''
open(out+"/var_half1.py","w").write(tmpl.replace("{what}","train rows 0-249").format(*k1))
open(out+"/var_half2.py","w").write(tmpl.replace("{what}","train rows 250-499").format(*k2))
# invariance tests on the snapshot itself
spec = importlib.util.spec_from_file_location("c", cand); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
rows = [{"a":d["a"],"b":d["b"],"c":d["c"]} for d in D]
base = m.predict(rows)
single = [m.predict([r])[0] for r in rows]
print("batch vs one-row-at-a-time max abs diff", max(abs(x-z) for x,z in zip(base,single)))
rnd = random.Random(0); perm = list(range(len(rows))); rnd.shuffle(perm)
sh = m.predict([rows[i] for i in perm])
print("shuffled-order max abs diff", max(abs(sh[j]-base[i]) for j,i in enumerate(perm)))
pert = [dict(r) for r in rows]
for r in pert[250:]: r["a"]+=100; r["b"]-=50; r["c"]*=7
print("perturb rows 250-499, outputs 0-249 max abs diff", max(abs(x-z) for x,z in zip(m.predict(pert)[:250], base[:250])))
again = m.predict(rows)
print("repeat-call max abs diff", max(abs(x-z) for x,z in zip(base,again)))
withy = m.predict([dict(r, y=1e6, id="x", c=-1e6) for r in rows])
print("inject y=1e6, id, c=-1e6: max abs diff", max(abs(x-z) for x,z in zip(base,withy)))
