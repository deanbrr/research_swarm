"""Engineering check: run the candidate through a selection-like timeline (decision years 20-31, 48 calls,
577 to about 1040 known outcomes) built by re-using public rows as fictitious later years. Timing and
validity only; the outcomes are fictitious, so no number here is a score."""
import sys, time, ast
import numpy as np
import replay
cand = sys.argv[1]
ov = {}
for kv in sys.argv[2:]:
    k, v = kv.split("=", 1)
    try: ov[k] = ast.literal_eval(v)
    except Exception: ov[k] = v
t = replay.load_table()
rng = np.random.default_rng(3)
n = t["deal_id"].shape[0]
# fill the pending outcomes of years 15-19 with outcomes of random resolved deals
known = t["outcome_period"] >= 0
pend = np.flatnonzero(~known); src = rng.choice(np.flatnonzero(known), size=pend.size)
for k in replay.OUTCOME:
    t[k][pend] = t[k][src]
t["outcome_period"] = t["period"] + 20
# later years 20-31 = copies of years 0-11
m = t["year"] <= 11
ext = {k: np.array(v[m]) for k, v in t.items()}
ext["year"] = ext["year"] + 20
ext["period"] = 4 * ext["year"] + ext["quarter"] - 1
ext["outcome_period"] = ext["period"] + 20
ext["deal_id"] = ext["deal_id"] + 100000
big = {k: np.concatenate([t[k], ext[k]]) for k in t}
scored = big["year"] >= 20
# the evaluator hides outcomes dated after the last scored quarter
last = int(big["period"][scored].max())
unseen = big["outcome_period"] > last
for k in replay.OUTCOME:
    big[k] = np.where(unseen, np.nan, big[k])
big["outcome_period"] = np.where(unseen, -1, big["outcome_period"])
mod = replay.load_candidate(cand, ov)
t0 = time.time()
p = replay.run_protocol(mod.predict, big, scored)[scored]
dt = time.time() - t0
print("overrides", ov)
print("calls: %d  deals forecast: %d  seconds: %.1f" % (len(np.unique(big["period"][scored])), int(scored.sum()), dt))
print("all finite and inside [0,1]: %s  min %.4f max %.4f mean %.4f" % (bool(np.all(np.isfinite(p) & (p >= 0) & (p <= 1))), p.min(), p.max(), p.mean()))
tr = mod._TRACE
print("known outcomes at first/last call: %d / %d ; damping factor first/last: %.3f / %.3f" % (tr[0][3], tr[-1][3], tr[0][2], tr[-1][2]))
