"""Test 4 (local part): my walk-forward variants must themselves be free of look-ahead, and what do they pick?

Usage: python -I t4_wf_local.py <kit_scripts_dir> <train.npz> <wf_candidate.py> [more candidates]

For each file: kit lookahead_check (perturbation + truncation), a cold call against calls in sequence, and
the configuration it holds on each day (a description of the variant's behaviour, not a score).
"""
import importlib.util
import sys
from collections import Counter

import numpy as np

kit_scripts, train_path = sys.argv[1:3]
sys.path.insert(0, kit_scripts)
from swarmlab.stats_finance import lookahead_check  # noqa: E402

z = np.load(train_path, allow_pickle=False)
F = np.asarray(z["features"], dtype=np.float64)
R = np.asarray(z["fwd_returns"], dtype=np.float64)
T, N, K = F.shape
data = np.zeros((T, N, K + 1))
data[:, :, :K] = F
data[1:, :, K] = R[:-1]


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


for path in sys.argv[3:]:
    print("=" * 30, path.replace("\\", "/").split("/")[-1])
    mod = load(path, "wf_a")

    def fn(d, mod=mod):
        n = d.shape[0]
        out = np.zeros((n, N))
        for t in range(n):
            out[t] = mod.positions(d[:t + 1, :, :K], d[1:t + 1, :, K])
        return out

    cuts = [0, 1, 5, 58, 59, 60, 61, 100, 250, 251, 400, 600, 800, 1000, 1200, 1400, 1497, 1498]
    rep = lookahead_check(fn, data, cuts, seed=0, scale=1.0, tol=0.0, truncation=True)
    print("lookahead_check: ok=%s cuts_checked=%s violations=%d" % (rep["ok"], rep["cuts_checked"], len(rep["violations"])))
    for v in rep["violations"][:5]:
        print("   violation:", v)

    seq = load(path, "wf_seq")
    W = np.zeros((T, N))
    picks = []
    for t in range(T):
        W[t] = seq.positions(F[:t + 1], R[:t])
        picks.append(seq._CONFIGS[seq._choice(t)])
    worst = 0.0
    for t in (0, 1, 59, 60, 61, 300, 700, 1100, 1499):
        cold = load(path, "wf_cold")
        w = np.asarray(cold.positions(F[:t + 1], R[:t]), dtype=float)
        worst = max(worst, float(np.max(np.abs(w - W[t]))))
    print("cold call vs calls in sequence on days 0, 1, 59, 60, 61, 300, 700, 1100, 1499: max_abs_diff=%.3e" % worst)

    for lo, hi in ((0, 60), (60, 500), (500, 1000), (1000, 1500)):
        c = Counter(picks[lo:hi])
        top = ", ".join("%s h=%g: %d" % (s, h, n) for (s, h), n in c.most_common(6))
        print("days %4d-%4d held configuration (days): %s" % (lo, hi - 1, top))
    switches = sum(1 for a, b in zip(picks[:-1], picks[1:]) if a != b)
    print("configuration switches over the 1500 days: %d ; share of days 500-1499 on a linear shape: %.3f ; on half-life 2-4: %.3f ; on half-life 0: %.3f"
          % (switches, np.mean([s == "linear" for s, h in picks[500:]]), np.mean([2.0 <= h <= 4.0 for s, h in picks[500:]]),
             np.mean([h == 0.0 for s, h in picks[500:]])))
