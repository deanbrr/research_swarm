"""Red team (d), stage r1e2: first call with long history and no state vs the book reached by daily calls (dev data)."""
import sys, importlib.util, numpy as np
d = np.load(sys.argv[1]); F = d["features"].astype(float); R = d["fwd_returns"].astype(float)
def load(path):
    spec = importlib.util.spec_from_file_location("c", path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
for p in sys.argv[2:]:
    m = load(p); T = F.shape[0]
    for t in range(T): w_full = np.asarray(m.positions(F[:t + 1], R[:t]), float)
    w_cold = np.asarray(load(p).positions(F, R[:T - 1]), float)
    print("%s cold_first_call_at_t=%d gross=%.6f abs_mean=%.2e sum_abs_diff_vs_daily_calls=%.2e" % (p, T - 1, np.abs(w_cold).sum(), abs(w_cold.mean()), np.abs(w_cold - w_full).sum()))
