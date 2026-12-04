"""Field note 3 applied to one choice: sector effects were added after a screen of about 20 non-note fields.
Null: 20 random 8-level factors (the sector labels permuted over deals); keep the one with the largest in-sample
chi-square on the resolved deals (the screen); measure what its 'sector effects' add to the block-CV gain.
Diagnostics on the public table, not evaluator scores.  usage: null_sector.py cand.py N"""
import sys
import numpy as np
import replay
cand, N = sys.argv[1], int(sys.argv[2])
table = replay.load_table()
known = table["outcome_period"] >= 0
y = table["loss"][known]
def chi2(lab):
    p = y.mean(); out = 0.0
    for s in range(8):
        m = lab[known] == s
        if m.any(): out += m.sum() * (y[m].mean() - p) ** 2
    return out / (p * (1 - p))
base_ov = {"ss_discount": 0.5}
mod = replay.load_candidate(cand, base_ov)
s0, _, _ = replay.block_cv(mod.predict, table)
mod = replay.load_candidate(cand, dict(base_ov, sector_n=400.0))
s1, _, _ = replay.block_cv(mod.predict, table)
print("block-CV gain without sector effects %+.6f ; with real sector effects (n=400) %+.6f ; increment %+.6f" % (s0["gain"], s1["gain"], s1["gain"] - s0["gain"]))
print("in-sample chi-square of the real sector factor (7 df): %.3f" % chi2(table["sector"]), flush=True)
rng = np.random.default_rng(7)
inc, chis = [], []
for i in range(N):
    best, bestc = None, -1.0
    for j in range(20):
        lab = rng.permutation(table["sector"])
        c = chi2(lab)
        if c > bestc: best, bestc = lab, c
    t = dict(table); t["pseudo_sector"] = best
    mod = replay.load_candidate(cand, dict(base_ov, sector_n=400.0, sector_key="pseudo_sector"))
    sn, _, _ = replay.block_cv(mod.predict, t)
    inc.append(sn["gain"] - s0["gain"]); chis.append(bestc)
    if (i + 1) % 25 == 0:
        print("  done %d" % (i + 1), flush=True)
inc = np.array(inc); chis = np.array(chis)
print("null (best of 20 random 8-level factors, %d draws): increment mean=%+.6f sd=%.6f p50=%+.6f p95=%+.6f max=%+.6f" % (N, inc.mean(), inc.std(ddof=1), np.median(inc), np.quantile(inc, .95), inc.max()))
print("null: chi-square of the screened factor mean=%.3f p50=%.3f p95=%.3f" % (chis.mean(), np.median(chis), np.quantile(chis, .95)))
print("real increment exceeds %d of %d null draws" % (int(((s1["gain"] - s0["gain"]) > inc).sum()), N))
