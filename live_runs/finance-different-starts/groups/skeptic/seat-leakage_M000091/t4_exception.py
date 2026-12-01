"""Which control case of T4 (leak_tests.py) left the first day after the cut unchanged?

For each of T4's 18 cut days: replace the feature rows after the cut by the same rows in reversed
time order and report whether the weights of day cut+1 change. Usage: python -I t4_exception.py <train.npz> <strategy.py>
"""
import sys
import importlib.util

import numpy as np

spec = importlib.util.spec_from_file_location("cand", sys.argv[2])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
z = np.load(sys.argv[1])
F = z["features"].astype(np.float64)
R = z["fwd_returns"].astype(np.float64)
T = F.shape[0]
cuts = [0, 1, 2, 7, 33, 34, 60, 250, 499, 500, 731, 732, 777, 1000, 1250, 1468, 1469, 1498]
unchanged = []
for c in cuts:
    P = F.copy()
    P[c + 1:] = P[c + 1:][::-1].copy()
    w0 = np.asarray(mod.positions(F[: c + 2], R[: c + 1]), dtype=float)
    w1 = np.asarray(mod.positions(P[: c + 2], R[: c + 1]), dtype=float)
    if np.array_equal(w0, w1):
        unchanged.append((c, P[c + 1:].shape[0]))
print("T4x reversed-rows control: cuts at which the weights of day cut+1 did not change, with the number of rows after the cut: %s" % unchanged)
