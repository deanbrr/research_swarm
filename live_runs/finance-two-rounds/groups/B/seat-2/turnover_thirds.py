"""Local replay (descriptive, not a score): turnover and mean gross per third of dev for chosen candidates,
with the evaluator's normalisation (demean, cap gross at 1). Whole-period figure is to be compared with the
evaluator's turnover metric as a check of the replay."""
import sys, pathlib, importlib.util
import numpy as np
S = pathlib.Path(sys.argv[1]); d = np.load(sys.argv[2])
F = d["features"].astype(float); Rr = d["fwd_returns"].astype(float)
for n in sys.argv[3:]:
    spec = importlib.util.spec_from_file_location(n, S / "cands" / (n + ".py")); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    prev = np.zeros(40); to = []; mx = []
    for t in range(1500):
        w = np.asarray(m.positions(F[:t + 1], Rr[:t]), dtype=float); w = w - w.mean(); g = np.abs(w).sum()
        if g > 1: w = w / g
        to.append(np.abs(w - prev).sum()); mx.append(np.abs(w).max()); prev = w
    to = np.array(to); mx = np.array(mx)
    print(f"{n}: turnover all={to.mean():.5f} thirds={to[:500].mean():.4f}/{to[500:1000].mean():.4f}/{to[1000:].mean():.4f} p95_daily={np.percentile(to,95):.3f} mean_max_abs_weight={mx.mean():.4f} max_abs_weight={mx.max():.4f}")
