"""Decision analysis for the finalist's two free choices (prior sd, box), at the state of the first
selection quarter (570 public outcomes known). Not a score: a model-based risk.
Belief about the truth: posterior of the logistic model given the 570 outcomes under a normal prior
N(haircut slope, s0^2) per SD of signal, for several s0 (how far the schedule may be off), by
Laplace approximation. For each design (fixed haircut slopes; learned slopes with prior sd s and a
box), the expected squared difference between its probabilities and the true ones, averaged over
the 773 public deals and over posterior draws."""
import importlib.util
import sys
import numpy as np

D = np.load(sys.argv[1])
d = {k: D[k] for k in D.files}
spec = importlib.util.spec_from_file_location("cand", "cand_e5_map_clamp.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
known = np.isfinite(d["loss"])
y = d["loss"][known]
X, slopes, bounds = mod._raw_features(d)
Z, _, sd = mod._standardise(X, X[:0])
m = slopes * sd
face = bounds * sd
Zk = Z[known]
k = Z.shape[1]
inf = np.full(k, np.inf)
sig = mod._sigmoid

designs = {"fixed haircut (E2)": (mod._intercept(Zk @ m, y), m)}
for s in (0.05, 0.075, 0.10, 0.15):
    designs["sd %.3f box [0,face]" % s] = mod._map_fit(Zk, y, m, s, np.minimum(0, face), np.maximum(0, face))
    designs["sd %.3f box [0,haircut]" % s] = mod._map_fit(Zk, y, m, s, np.minimum(0, m), np.maximum(0, m))
    designs["sd %.3f no box" % s] = mod._map_fit(Zk, y, m, s, -inf, inf)

rng = np.random.default_rng(11)
Z1 = np.column_stack([np.ones(Z.shape[0]), Z])
Zk1 = Z1[known]
print("expected squared probability error x 1e4 (lower is better); columns = belief s0 about the schedule's error")
beliefs = (0.03, 0.05, 0.075, 0.10, 0.15, 0.25)
table = {name: [] for name in designs}
for s0 in beliefs:
    a0, b0 = mod._map_fit(Zk, y, m, s0, -inf, inf)
    v = np.concatenate([[a0], b0])
    p = sig(Zk1 @ v)
    H = (Zk1 * (p * (1 - p))[:, None]).T @ Zk1 + np.diag([0.0] + [1.0 / s0 ** 2] * k)
    cov = np.linalg.inv(H)
    draws = rng.multivariate_normal(v, cov, size=4000)
    ptrue = sig(draws @ Z1.T)                       # [draws, deals]
    for name, (a, b) in designs.items():
        pc = sig(a + Z @ b)
        table[name].append(1e4 * float(np.mean((ptrue - pc[None, :]) ** 2)))
print("%-28s" % "design" + " ".join("s0=%.3f" % s for s in beliefs))
for name, row in table.items():
    print("%-28s" % name + " ".join("%8.2f" % v for v in row))
print("\nregret against the best design in each column (x 1e4), and the worst regret of each design")
best = np.min(np.array(list(table.values())), axis=0)
for name, row in table.items():
    reg = np.array(row) - best
    print("%-28s" % name + " ".join("%8.2f" % v for v in reg) + "   max %.2f" % reg.max())
