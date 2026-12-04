"""Field note 3 applied to a second choice: a sponsor effect (one empirical-Bayes step, prior N(0, tau^2) on the
log-odds, tau 0.3). Null: sponsor labels permuted over deals. K=1: one permuted factor (the family taken as
pre-specified). K=20: the permuted factor with the largest overdispersion statistic among 20 (the family taken as
screened). Statistic and leave-three-years-out increment are those used for the real sponsor factor.
Diagnostics on the public table, not evaluator scores.  usage: null_sponsor_eb.py cand.py N"""
import sys
import numpy as np
import replay
cand, N = sys.argv[1], int(sys.argv[2])
table = replay.load_table()
blocks = [[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11], [12, 13, 14]]
mod = replay.load_candidate(cand, {})
s0, pc, _ = replay.block_cv(mod.predict, table)
parts = [replay.reindex_for_block(table, b) for b in blocks]
ids = np.concatenate([t["deal_id"][sc] for t, sc, _ in parts])
yy = np.concatenate([t["loss"][sc] for t, sc, _ in parts])
pos = {int(d): i for i, d in enumerate(table["deal_id"])}
row = np.array([pos[int(d)] for d in ids])
def stat(lab):
    sp = lab[row]; chi = 0.0; df = 0
    for sid in np.unique(sp):
        mm = sp == sid
        if mm.sum() >= 4:
            chi += (yy[mm].sum() - pc[mm].sum()) ** 2 / np.sum(pc[mm] * (1 - pc[mm])); df += 1
    return chi - df
def inc(lab, tau=0.3):
    t = dict(table); t["perm_sponsor"] = lab
    m = replay.load_candidate(cand, {"sponsor_tau": tau, "sponsor_key": "perm_sponsor"})
    s, _, _ = replay.block_cv(m.predict, t)
    return s["gain"] - s0["gain"]
real_inc = inc(table["sponsor"])
print("leave-three-years-out gain without sponsor effect %+.6f ; increment from the real sponsor effect (tau 0.3) %+.6f ; overdispersion statistic (chi-square minus count) %+.3f" % (s0["gain"], real_inc, stat(table["sponsor"])), flush=True)
rng = np.random.default_rng(11)
i1, i20, st1, st20 = [], [], [], []
for i in range(N):
    labs = [rng.permutation(table["sponsor"]) for _ in range(20)]
    st = [stat(l) for l in labs]
    j = int(np.argmax(st))
    a = inc(labs[0]); b = a if j == 0 else inc(labs[j])
    i1.append(a); i20.append(b); st1.append(st[0]); st20.append(st[j])
    if (i + 1) % 25 == 0:
        print("  done %d" % (i + 1), flush=True)
i1, i20 = np.array(i1), np.array(i20)
print("null K=1 (one permuted sponsor factor, %d draws): increment mean=%+.6f sd=%.6f p95=%+.6f max=%+.6f ; real increment exceeds %d of %d" % (N, i1.mean(), i1.std(ddof=1), np.quantile(i1, .95), i1.max(), int((real_inc > i1).sum()), N))
print("null K=20 (best of 20 permuted sponsor factors, %d draws): increment mean=%+.6f sd=%.6f p95=%+.6f max=%+.6f ; real increment exceeds %d of %d" % (N, i20.mean(), i20.std(ddof=1), np.quantile(i20, .95), i20.max(), int((real_inc > i20).sum()), N))
print("null K=1: overdispersion statistic mean=%+.3f p95=%+.3f ; real statistic exceeds %d of %d" % (np.mean(st1), np.quantile(st1, .95), int((stat(table["sponsor"]) > np.array(st1)).sum()), N))
print("null K=20: statistic of the screened factor mean=%+.3f p50=%+.3f p95=%+.3f ; real statistic exceeds %d of %d" % (np.mean(st20), np.median(st20), np.quantile(st20, .95), int((stat(table["sponsor"]) > np.array(st20)).sum()), N))
