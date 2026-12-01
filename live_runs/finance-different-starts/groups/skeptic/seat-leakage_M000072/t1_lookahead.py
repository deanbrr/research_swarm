"""Test 1: future-perturbation invariance of the snapshot 3643665e5ffa (zema_f03_h3.py), on train.npz.

Usage: python -I t1_lookahead.py <kit_scripts_dir> <train.npz> <snapshot.py> <series_json_of_my_dev_eval>

What is done
  a. kit lookahead_check (perturbation + truncation) on fn(data) = the book of every day, where the
     candidate is called day by day exactly as the evaluator documents: positions(features[:t+1], fwd[:t]).
     The return channel is stored at the row where it becomes KNOWN (fwd[s-1] at row s), so that a cut at t
     perturbs every feature row after t and every return not yet realised at the close of day t.
  b. positive control: the same harness with the candidate handed ONE ROW TOO MANY (an off-by-one
     evaluator) must be reported as a violation, otherwise the harness has no power.
  c. worker-style buffers that physically hold the future beyond the handed view (stronger than the
     evaluator, whose buffers hold zeros): the output of every day must be bit-identical when the future
     part of the buffer is replaced by garbage.
  d. no hidden state: calls in a random order equal calls in sequence; inputs are not modified.
  e. replication of the evaluator's daily net series from the documented alignment (a check of MY harness
     against the evaluator, not a score).
"""
import hashlib
import importlib.util
import json
import sys

import numpy as np

kit_scripts, train_path, snap_path, series_path = sys.argv[1:5]
sys.path.insert(0, kit_scripts)
from swarmlab.stats_finance import lookahead_check  # noqa: E402


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


z = np.load(train_path, allow_pickle=False)
F = np.asarray(z["features"], dtype=np.float64)
R = np.asarray(z["fwd_returns"], dtype=np.float64)
T, N, K = F.shape
print(f"panel: features {F.shape} fwd_returns {R.shape} finite={bool(np.isfinite(F).all() and np.isfinite(R).all())}")
print("snapshot sha256:", hashlib.sha256(open(snap_path, "rb").read()).hexdigest())

cand = load_module(snap_path, "cand_snapshot")
names = sorted(n for n in vars(cand) if not n.startswith("__"))
print("module-level names of the snapshot:", names)
print("defines fit:", hasattr(cand, "fit"))
print("constants: FEATURE=%r HALF_LIFE=%r LAG=%r WINDOW_HALF_LIVES=%r" % (cand.FEATURE, cand.HALF_LIFE, cand.LAG, cand.WINDOW_HALF_LIVES))

# ---- a. kit lookahead_check ------------------------------------------------------------------
data = np.zeros((T, N, K + 1))
data[:, :, :K] = F
data[1:, :, K] = R[:-1]          # row s carries the return realised over the day that ends at s


def book(positions, extra_rows=0):
    def fn(d):
        n = d.shape[0]
        out = np.zeros((n, N))
        for t in range(n):
            hi = min(t + 1 + extra_rows, n)
            fh = d[:hi, :, :K]
            rh = d[1:hi, :, K]
            fh.flags.writeable = False
            rh.flags.writeable = False
            out[t] = positions(fh, rh)
        return out
    return fn


cuts = sorted(set(list(range(0, 12)) + list(range(116, 126)) + list(range(50, 1450, 50))
                  + [499, 500, 999, 1000] + list(range(1488, 1499))))
rep = lookahead_check(book(cand.positions), data, cuts, seed=0, scale=1.0, tol=0.0, truncation=True)
print("a. lookahead_check snapshot: ok=%s cuts_checked=%s n=%s truncation=%s tol=%s violations=%d"
      % (rep["ok"], rep["cuts_checked"], rep["n"], rep["truncation"], rep["tol"], len(rep["violations"])))
rep3 = lookahead_check(book(cand.positions), data, cuts, seed=7, scale=25.0, tol=0.0, truncation=False)
print("a2. lookahead_check snapshot, noise 25 sd, seed 7: ok=%s cuts_checked=%s violations=%d"
      % (rep3["ok"], rep3["cuts_checked"], len(rep3["violations"])))

# ---- b. positive control: one row too many ----------------------------------------------------
rep_bad = lookahead_check(book(cand.positions, extra_rows=1), data, cuts, seed=0, scale=1.0, tol=0.0, truncation=True)
kinds = sorted({v["kind"] for v in rep_bad["violations"]})
worst = max((v["max_abs_diff"] for v in rep_bad["violations"]), default=0.0)
print("b. positive control (candidate handed one row too many): ok=%s violations=%d kinds=%s max_abs_diff=%.6f"
      % (rep_bad["ok"], len(rep_bad["violations"]), kinds, worst))

# ---- c. worker-style buffers holding the future beyond the view -------------------------------
rng = np.random.default_rng(1)
garbageF = rng.normal(0.0, 50.0, size=F.shape)
garbageR = rng.normal(0.0, 1.0, size=R.shape)
max_diff_c = 0.0
changed_days = 0
W = np.zeros((T, N))
for t in range(T):
    fh = F[:t + 1]
    rh = R[:t]
    w_true = np.asarray(cand.positions(fh, rh), dtype=float)
    W[t] = w_true
    bufF = F.copy()
    bufR = R.copy()
    bufF[t + 1:] = garbageF[t + 1:]       # every feature row dated after t
    bufR[t:] = garbageR[t:]               # every return not realised at the close of t (label of t included)
    w_pert = np.asarray(cand.positions(bufF[:t + 1], bufR[:t]), dtype=float)
    d = float(np.max(np.abs(w_true - w_pert)))
    max_diff_c = max(max_diff_c, d)
    changed_days += int(d != 0.0)
print("c. future part of the buffer replaced by garbage, all %d days: days with any change=%d max_abs_diff=%r"
      % (T, changed_days, max_diff_c))

# the same garbage, once it is HISTORY, must move the book (the test can see a change)
moved = 0
for t in range(1, T):
    bufF = F.copy()
    bufF[t] = garbageF[t]                 # today's row is replaced
    w_pert = np.asarray(cand.positions(bufF[:t + 1], R[:t]), dtype=float)
    moved += int(np.max(np.abs(W[t] - w_pert)) > 1e-6)
print("c2. control: garbage in TODAY's row changes the book on %d of %d days" % (moved, T - 1))

# ---- d. no hidden state -----------------------------------------------------------------------
order = np.random.default_rng(2).permutation(T)
max_diff_d = 0.0
for t in order:
    w = np.asarray(cand.positions(F[:t + 1], R[:t]), dtype=float)
    max_diff_d = max(max_diff_d, float(np.max(np.abs(w - W[t]))))
print("d. calls in random order vs calls in sequence, all %d days: max_abs_diff=%r" % (T, max_diff_d))
# returns_hist is ignored: pass rubbish returns
max_diff_r = 0.0
for t in range(0, T, 7):
    w = np.asarray(cand.positions(F[:t + 1], garbageR[:t]), dtype=float)
    max_diff_r = max(max_diff_r, float(np.max(np.abs(w - W[t]))))
print("d2. returns_hist replaced by garbage (every 7th day): max_abs_diff=%r" % max_diff_r)
# rows older than the 121-row window do not matter; rows inside it do
t = 1000
bufF = F.copy()
bufF[: t - 121 + 1] = garbageF[: t - 121 + 1]
w_old = np.asarray(cand.positions(bufF[:t + 1], R[:t]), dtype=float)
print("d3. day 1000: garbage in rows 0..%d (older than the window): max_abs_diff=%r" % (t - 121, float(np.max(np.abs(w_old - W[t])))))

# ---- e. replicate the evaluator's series ------------------------------------------------------
def normalise(raw):
    m = float(np.max(np.abs(raw)))
    if m == 0.0:
        return np.zeros_like(raw)
    u = raw / m
    d = u - u.mean()
    d = d - d.mean()
    if float(np.max(np.abs(d))) < 1e-12:
        return np.zeros_like(raw)
    g = float(np.abs(d).sum())
    return d / g if g > 1.0 / m else d * m


Wn = np.vstack([normalise(W[t]) for t in range(T)])
gross = (Wn * R).sum(axis=1)
prev = np.vstack([np.zeros((1, N)), Wn[:-1]])
turn = np.abs(Wn - prev).sum(axis=1)
net = gross - 0.0010 * turn
ser = json.load(open(series_path))
ev = np.asarray(ser["unit_scores"], dtype=float)
print("e. my replication of the daily net series vs the evaluator's series file: n=%d max_abs_diff=%.3e"
      % (ev.size, float(np.max(np.abs(net - ev)))))
# the same weights booked one day late / one day early do NOT reproduce it (the alignment is identified)
gross_late = (Wn[:-1] * R[1:]).sum(axis=1)
gross_early = (Wn[1:] * R[:-1]).sum(axis=1)
print("e2. gross of day t booked against fwd[t+1]: max_abs_diff to the evaluator's gross=%.3e ; against fwd[t-1]: %.3e"
      % (float(np.max(np.abs(gross_late - (ev + 0.0010 * turn)[:-1]))), float(np.max(np.abs(gross_early - (ev + 0.0010 * turn)[1:])))))
print("e3. mean turnover in my replication=%.10f ; first-day turnover=%.6f" % (float(turn.mean()), float(turn[0])))
