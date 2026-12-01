"""Test 2b: the evaluator's own hand-off loop, including the cold-start path used on held-out splits, on PUBLIC data.

Usage: python -I -B t9_heldout_path.py <run>/evaluator <seat>/evalcopy <train.npz> <snapshot.py> <probe_cold.py>

`swarm eval` on the dev split never takes the path a held-out split takes (one HISTORY message with everything
before the first scored day, then one STEP per day).  This script calls `run_candidate` of a byte-identical
COPY of evaluator/evaluate.py (which starts the copy of worker.py in its own process, exactly as the evaluator
does) on the public dev panel arranged as a pseudo held-out slice: first scored day 1145, 355 days.
`run_candidate` returns the raw weights only.  NO SCORE IS COMPUTED HERE and none is reported.

  A. first = 0 (the dev path): the loop's weights against my in-process calls positions(features[:t+1], fwd[:t]).
  B. first = 1145 (the held-out path): the same comparison for the snapshot, and the cold probe, which trades
     only if its first call decides day 1145 with rows 0..1145 / 0..1144 and every later call adds one day.
     Controls: the probe under first = 1144 and first = 1146 must not trade.
  C. the decisive test through the real loop: features after a cut day and every return not realised at the cut
     replaced by garbage before the loop is run; weights up to the cut must be bit-identical.
"""
import hashlib
import importlib.util
import sys

import numpy as np

sys.dont_write_bytecode = True
orig_dir, copy_dir, train_path, snap_path, probe_path = sys.argv[1:6]

for name in ("evaluate.py", "worker.py"):
    a = hashlib.sha256(open(f"{orig_dir}/{name}", "rb").read()).hexdigest()
    b = hashlib.sha256(open(f"{copy_dir}/{name}", "rb").read()).hexdigest()
    print("%s: my copy is byte-identical to the run's evaluator file: %s (sha256 %s)" % (name, a == b, b[:16]))

spec = importlib.util.spec_from_file_location("evaluate_copy", f"{copy_dir}/evaluate.py")
ev = importlib.util.module_from_spec(spec)
sys.modules["evaluate_copy"] = ev
spec.loader.exec_module(ev)

z = np.load(train_path, allow_pickle=False)
F = np.asarray(z["features"], dtype=np.float64)
R = np.asarray(z["fwd_returns"], dtype=np.float64)
T, N, K = F.shape

spec = importlib.util.spec_from_file_location("cand_snapshot", snap_path)
cand = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cand)
W = np.vstack([np.asarray(cand.positions(F[:t + 1], R[:t]), dtype=float) for t in range(T)])


def loop(path, feats, rets, first):
    w, failure, secs = ev.run_candidate(path, feats, rets, first, T, 120.0, True)
    if failure is not None:
        print("   FAILURE:", failure.kind, failure.day, failure.detail[-300:])
        return None
    return w


# ---- A
wA = loop(snap_path, F, R, 0)
print("A. evaluator loop, first=0, snapshot: %d days; weights vs my in-process calls: max_abs_diff=%r"
      % (wA.shape[0], float(np.max(np.abs(wA - W)))))

# ---- B
FIRST = 1145
wB = loop(snap_path, F, R, FIRST)
print("B. evaluator loop, first=%d (history sent in one piece, then one day at a time), snapshot: %d days; weights vs calls in sequence from day 0: max_abs_diff=%r"
      % (FIRST, wB.shape[0], float(np.max(np.abs(wB - W[FIRST:])))))
wP = loop(probe_path, F, R, FIRST)
traded = int((np.abs(wP).sum(axis=1) > 0.0).sum())
print("B. cold probe under first=%d: days traded %d of %d; its weights vs the snapshot's: max_abs_diff=%r"
      % (FIRST, traded, wP.shape[0], float(np.max(np.abs(wP - W[FIRST:])))))
for f in (FIRST - 1, FIRST + 1):
    wC = loop(probe_path, F, R, f)
    print("B. control, cold probe (expects its first call on day %d) under first=%d: days traded %d of %d"
          % (FIRST, f, int((np.abs(wC).sum(axis=1) > 0.0).sum()), wC.shape[0]))

# ---- C
rng = np.random.default_rng(11)
gF = rng.normal(0.0, 50.0, size=F.shape)
gR = rng.normal(0.0, 1.0, size=R.shape)
total_same, total_checked, total_after, changed_after = 0, 0, 0, 0
for t0 in (0, 1, 120, 121, 500, 999, 1300, 1498):
    F2, R2 = F.copy(), R.copy()
    F2[t0 + 1:] = gF[t0 + 1:]
    R2[t0:] = gR[t0:]
    w2 = loop(snap_path, F2, R2, 0)
    same = int(sum(np.array_equal(w2[t], wA[t]) for t in range(t0 + 1)))
    after = int(sum(not np.array_equal(w2[t], wA[t]) for t in range(t0 + 1, T)))
    total_same += same
    total_checked += t0 + 1
    total_after += T - t0 - 1
    changed_after += after
    print("C. cut day %4d: days up to the cut bit-identical %d of %d; days after the cut that changed %d of %d"
          % (t0, same, t0 + 1, after, T - t0 - 1))
print("C. total over 8 cuts: days at or before the cut bit-identical %d of %d; days after the cut that changed %d of %d"
      % (total_same, total_checked, changed_after, total_after))
