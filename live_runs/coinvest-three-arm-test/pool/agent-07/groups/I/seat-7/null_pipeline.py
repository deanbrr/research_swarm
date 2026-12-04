"""Field note 3 (no-skill null for the whole pipeline): shuffle the outcomes within decision year, rerun the
walk-forward replay of the candidate, and compare the real gain with the null distribution.
Diagnostics on the public table, not evaluator scores.  usage: null_pipeline.py cand.py N key=value..."""
import sys, ast
import numpy as np
import replay
cand, N = sys.argv[1], int(sys.argv[2])
ov = {}
for kv in sys.argv[3:]:
    k, v = kv.split("=", 1)
    try: ov[k] = ast.literal_eval(v)
    except Exception: ov[k] = v
table = replay.load_table()
mod = replay.load_candidate(cand, ov)
s, _, _ = replay.walk_forward(mod.predict, table)
print("config overrides:", ov)
print("real: gain=%+.6f t_year=%+.3f b=%+.3f" % (s["gain"], s["t_year"], s["b"]), flush=True)
rng = np.random.default_rng(20261204)
known = table["outcome_period"] >= 0
gains, ts, bs = [], [], []
for i in range(N):
    t = {k: np.array(v) for k, v in table.items()}
    for y in np.unique(t["year"][known]):
        idx = np.flatnonzero(known & (t["year"] == y))
        perm = rng.permutation(idx)
        for k in replay.OUTCOME:
            t[k][idx] = table[k][perm]
    mod = replay.load_candidate(cand, ov)
    sn, _, _ = replay.walk_forward(mod.predict, t)
    gains.append(sn["gain"]); ts.append(sn["t_year"]); bs.append(sn["b"])
    if (i + 1) % 50 == 0:
        print("  done %d" % (i + 1), flush=True)
g = np.array(gains); tt = np.array(ts)
print("null (outcomes shuffled within decision year, %d draws): gain mean=%+.6f sd=%.6f p95=%+.6f p99=%+.6f max=%+.6f" % (N, g.mean(), g.std(ddof=1), np.quantile(g, .95), np.quantile(g, .99), g.max()))
print("null: t_year mean=%+.3f p95=%+.3f max=%+.3f ; slope b mean=%+.3f" % (tt.mean(), np.quantile(tt, .95), tt.max(), np.nanmean(bs)))
print("real gain exceeds %d of %d null draws" % (int((s["gain"] > g).sum()), N))
print("real t_year exceeds %d of %d null draws" % (int((s["t_year"] > tt).sum()), N))
