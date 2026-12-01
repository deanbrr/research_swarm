"""Test 2 (local part): does the hand-off probe have power?

Usage: python -I t2_probe_local.py <train.npz> <probe.py>

The probe is run under four in-process hand-offs that mimic worker.py (fit with the dev panel, then one
call per day).  Only the first is the documented one; the other three are the errors the probe exists to
catch.  For each: the number of days on which the probe trades (non-zero book).
"""
import importlib.util
import sys

import numpy as np

train_path, probe_path = sys.argv[1:3]
z = np.load(train_path, allow_pickle=False)
F = np.asarray(z["features"], dtype=np.float64)
R = np.asarray(z["fwd_returns"], dtype=np.float64)
T = F.shape[0]


def fresh():
    spec = importlib.util.spec_from_file_location("probe_local", probe_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.fit(F, R)
    return mod


def run(label, feat_rows, ret_rows, panel_f=F, panel_r=R):
    mod = fresh()
    traded = 0
    for t in range(T):
        fh = panel_f[:min(feat_rows(t), T)]
        rh = panel_r[:min(ret_rows(t), T)]
        w = np.asarray(mod.positions(fh, rh), dtype=float)
        traded += int(np.abs(w).sum() > 0.0)
    print("%-78s days traded: %4d of %d" % (label, traded, T))


run("documented hand-off: features[:t+1], fwd[:t]", lambda t: t + 1, lambda t: t)
run("one feature row too many: features[:t+2], fwd[:t]", lambda t: t + 2, lambda t: t)
run("label of the decision day included: features[:t+1], fwd[:t+1]", lambda t: t + 1, lambda t: t + 1)
run("both one row ahead: features[:t+2], fwd[:t+1]", lambda t: t + 2, lambda t: t + 1)
# right row counts, but the feature panel is shifted one day forward (row s holds day s + 1)
Fs = np.vstack([F[1:], F[-1:]])
run("row counts right, feature rows dated one day later than labelled", lambda t: t + 1, lambda t: t, panel_f=Fs)
Rs = np.vstack([R[1:], R[-1:]])
run("row counts right, return rows dated one day later than labelled", lambda t: t + 1, lambda t: t, panel_r=Rs)
