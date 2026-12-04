"""Check that a final candidate file reproduces the replay of the reference configuration, never uses its
fallback on the public table, and runs through a selection-like timeline. No scores reported: max abs
difference of probabilities against the reference configuration only."""
import sys, time
import numpy as np
import replay
path, tau = sys.argv[1], sys.argv[2]
table = replay.load_table()
m = replay.dev_mask(table)
ref = replay.load_candidate("cand_eb.py", {"sponsor_tau": float(tau)})
p_ref = replay.run_protocol(ref.predict, table, m)[m]
fin = replay.load_candidate(path)
calls = {"n": 0, "fallback": 0}
orig = fin._forecast
def counted(h, c, r):
    calls["n"] += 1
    try:
        return orig(h, c, r)
    except Exception:
        calls["fallback"] += 1
        raise
fin._forecast = counted
p_fin = replay.run_protocol(fin.predict, table, m)[m]
print("walk-forward years 5-14: max abs difference of probabilities, final file vs cand_eb(sponsor_tau=%s): %.3e" % (tau, np.max(np.abs(p_fin - p_ref))))
print("calls %d, fallbacks %d, min p %.4f, max p %.4f" % (calls["n"], calls["fallback"], p_fin.min(), p_fin.max()))
# selection-like timeline (fictitious later years; timing and validity only)
t = replay.load_table()
rng = np.random.default_rng(3)
known = t["outcome_period"] >= 0
pend = np.flatnonzero(~known); src = rng.choice(np.flatnonzero(known), size=pend.size)
for k in replay.OUTCOME:
    t[k][pend] = t[k][src]
t["outcome_period"] = t["period"] + 20
mm = t["year"] <= 11
ext = {k: np.array(v[mm]) for k, v in t.items()}
ext["year"] = ext["year"] + 20; ext["period"] = 4 * ext["year"] + ext["quarter"] - 1
ext["outcome_period"] = ext["period"] + 20; ext["deal_id"] = ext["deal_id"] + 100000
ext["sponsor"] = np.where(rng.random(ext["sponsor"].shape[0]) < 0.3, ext["sponsor"] + 500, ext["sponsor"])  # some new sponsors
big = {k: np.concatenate([t[k], ext[k]]) for k in t}
scored = big["year"] >= 20
last = int(big["period"][scored].max()); unseen = big["outcome_period"] > last
for k in replay.OUTCOME:
    big[k] = np.where(unseen, np.nan, big[k])
big["outcome_period"] = np.where(unseen, -1, big["outcome_period"])
calls["n"] = calls["fallback"] = 0
t0 = time.time()
p = replay.run_protocol(fin.predict, big, scored)[scored]
print("selection-like timeline: %d calls, %d deals, %.1f s, fallbacks %d, all usable %s, min %.4f max %.4f" % (
    calls["n"], int(scored.sum()), time.time() - t0, calls["fallback"], bool(np.all(np.isfinite(p) & (p >= 0) & (p <= 1))), p.min(), p.max()))
# degenerate inputs
h0 = {k: v[:0] for k, v in table.items()}
c0 = {k: v[:5] for k, v in table.items() if k not in replay.OUTCOME and k != "outcome_period"}
print("empty history ->", fin.predict(h0, c0))
h1 = {k: np.array(v[:60]) for k, v in table.items()}; h1["loss"][:] = np.nan; h1["loss"][:3] = [0.0, 0.0, 0.0]
print("three known outcomes, all zero ->", np.round(fin.predict(h1, c0), 4))
h2 = {k: np.array(v[:200]) for k, v in table.items()}
c2 = {k: np.array(v) for k, v in c0.items()}; c2["response_days"][:] = 0.0; c2["gp_commitment"][:] = 0.0; c2["leverage"][:] = np.nan
print("odd current values ->", np.round(fin.predict(h2, c2), 4))
