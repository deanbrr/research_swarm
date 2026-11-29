# /// script
# dependencies = ["numpy"]
# ///
"""Future-perturbation invariance + cold-start test for candidate 6ce9ffb93e42 (a_w250_burst.py)."""
import sys, importlib.util
import numpy as np
cand, data = sys.argv[1], sys.argv[2]
d = np.load(data)
print("keys", {k: d[k].shape for k in d.files})
X = d["features"]; Y = d["fwd_returns"]
T = X.shape[0]

def fresh():
    spec = importlib.util.spec_from_file_location("cand", cand)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

def run(X, Y, start=0, end=None):
    m = fresh(); out = {}
    for t in range(start, end if end is not None else T):
        f = X[:t+1].view(); r = Y[:t].view(); f.flags.writeable = False; r.flags.writeable = False
        out[t] = np.array(m.positions(f, r), dtype=float)
    return out

base = run(X, Y)
nz = sum(1 for t in base if np.abs(base[t]).sum() > 0)
print(f"baseline run: {T} days, {nz} with non-zero book")
rng = np.random.default_rng(7)
# Test 1: scramble everything dated after cut (features > cut, returns >= cut i.e. labels not known at close of cut)
for cut in (300, 700, 1100, 1400):
    X2 = X.copy(); Y2 = Y.copy()
    X2[cut+1:] = rng.standard_normal(X2[cut+1:].shape) * 5 + 3
    Y2[cut:] = rng.standard_normal(Y2[cut:].shape) * 0.5
    p = run(X2, Y2)
    dpre = max(np.abs(p[t] - base[t]).max() for t in range(0, cut+1))
    dpost = max(np.abs(p[t] - base[t]).max() for t in range(cut+1, T))
    print(f"test1 cut={cut}: max|dw| days<=cut = {dpre:.3e} ; max|dw| days>cut = {dpost:.3e}")
# Test 2: perturb only the label of the decision day (returns_hist is not even passed it; simulate an evaluator handing one extra row)
m = fresh(); worst = 0.0
for t in range(0, T-1):
    w = np.array(m.positions(X[:t+1], Y[:t]), dtype=float)
    worst = max(worst, np.abs(w - base[t]).max())
print(f"test2 determinism rerun: max|dw| = {worst:.3e}")
# Test 3: cold start (held-out style: first call already carries long history) vs incremental
for start in (800, 1200, 1450):
    p = run(X, Y, start=start)
    dd = max(np.abs(p[t] - base[t]).max() for t in range(start, T))
    print(f"test3 cold start at t={start}: max|dw| vs incremental over days {start}..{T-1} = {dd:.3e}")
# Test 4: extra future rows handed in (features_hist longer than it should be is impossible by interface);
# instead check the candidate never indexes returns row t: give returns_hist with row t-1 perturbed -> must change later, row beyond not present.
# Sensitivity control: perturbing PAST data must change outputs (shows the test can fail).
X3 = X.copy(); Y3 = Y.copy(); Y3[600:650] = rng.standard_normal(Y3[600:650].shape) * 0.5
p = run(X3, Y3)
dpre = max(np.abs(p[t] - base[t]).max() for t in range(0, 601))
dpost = max(np.abs(p[t] - base[t]).max() for t in range(601, T))
print(f"test4 control, past returns rows 600..649 scrambled: max|dw| days<=600 = {dpre:.3e} ; days>600 = {dpost:.3e}")
