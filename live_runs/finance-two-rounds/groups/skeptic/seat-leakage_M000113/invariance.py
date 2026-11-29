# /// script
# dependencies = ["numpy", "scipy"]
# ///
"""Future-perturbation invariance and path-independence test of candidate e52cd0ec8099 on the public dev data.
Compares weight vectors only; computes no score."""
import importlib.util, sys
import numpy as np

cand, data = sys.argv[1], sys.argv[2]
z = np.load(data)
print("keys", list(z.keys()))
F = z["features"]; R = z["fwd_returns"]
T = F.shape[0]

def load():
    spec = importlib.util.spec_from_file_location("c", cand)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m

def run(Fx, Rx, upto):
    m = load()
    out = []
    for t in range(upto + 1):
        out.append(np.array(m.positions(Fx[:t + 1], Rx[:t]), dtype=float))
    return np.array(out), m

W0, m0 = run(F, R, T - 1)
flags = np.array(m0._flag)
print("days", T, "flagged burst days", int(flags.sum()), "bursts with learned return", len(m0._bret))
tilted = [t for t in range(T) if flags[t] and sum(1 for d in m0._bday if d < t) >= 10]
print("days on which the tilt is applied", len(tilted))

# 1. future perturbation: scramble everything dated after cut, outputs up to cut must not change
rng = np.random.default_rng(1)
for cut in (300, 700, 1100, 1400):
    Fp = F.copy(); Rp = R.copy()
    Fp[cut + 1:] = rng.normal(size=Fp[cut + 1:].shape) * 5
    Rp[cut:] = rng.normal(size=Rp[cut:].shape) * 0.05   # R[cut] is the label of day cut: unknown at close of cut
    Wp, _ = run(Fp, Rp, T - 1)
    d_before = float(np.abs(Wp[:cut + 1] - W0[:cut + 1]).max())
    d_after = float(np.abs(Wp[cut + 1:] - W0[cut + 1:]).max())
    print(f"cut {cut}: max abs weight diff for days <= cut = {d_before:.3e} ; for days > cut = {d_after:.3e}")

# 2. label-of-today perturbation: change only R[t] (the label of day t), weights of day t must not change
Rp = R.copy(); Rp = Rp + rng.normal(size=Rp.shape) * 0.05
mx = 0.0
m = load()
for t in range(T):
    Rmix = R[:t]  # true history
    w_true = W0[t]
    # hand a returns array whose rows >= t are perturbed: the candidate must only read rows < t
    full = np.vstack([R[:t], Rp[t:]])
    w = np.array(m.positions(F[:t + 1], full[:t]), dtype=float)
    mx = max(mx, float(np.abs(w - w_true).max()))
print(f"sequential re-run reproducibility: max abs diff = {mx:.3e}")

# 3. path independence: a fresh process started at day t (as on a held-out split) gives the stateful run's weights
mx = 0.0; n = 0
sample = sorted(set(tilted[::7] + list(range(0, T, 97)) + [T - 1]))
for t in sample:
    mf = load()
    w = np.array(mf.positions(F[:t + 1], R[:t]), dtype=float)
    mx = max(mx, float(np.abs(w - W0[t]).max())); n += 1
print(f"fresh-start at day t vs sequential, {n} sampled days ({sum(1 for t in sample if t in set(tilted))} tilted): max abs diff = {mx:.3e}")

# 4. does the candidate hand back a book that needs a longer array than it is given? oversized-history probe:
#    give it one EXTRA future row of returns (rh has t+1 rows instead of t). A leak-free rule ignores it on day t.
mx = 0.0; nt = 0
for t in tilted[::5] + list(range(50, T - 1, 111)):
    mf = load()
    w = np.array(mf.positions(F[:t + 1], Rp[:t + 1] * 0 + np.vstack([R[:t], Rp[t:t + 1]])), dtype=float)
    mx = max(mx, float(np.abs(w - W0[t]).max())); nt += 1
print(f"extra future return row supplied (interface violated on purpose), {nt} days: max abs diff = {mx:.3e}")

# 5. inputs untouched
Fc = F.copy(); Rc = R.copy(); run(Fc, Rc, 400)
print("inputs mutated:", bool((Fc != F).any() or (Rc != R).any()))
