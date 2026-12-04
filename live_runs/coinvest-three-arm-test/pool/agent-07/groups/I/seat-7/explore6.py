"""(1) Hamill-Juras check: is the dev gain made inside decision years, or by tracking the year's base rate?
   (2) sponsor overdispersion of losses beyond the cue model (is there a sponsor effect to learn?).
Diagnostics on the public table, not evaluator scores."""
import numpy as np
import replay
table = replay.load_table()
mod = replay.load_candidate("cand_base.py", {"ss_discount": 0.5, "a_scale": 0.9})
m = replay.dev_mask(table)
p = replay.run_protocol(mod.predict, table, m)[m]
base = replay.run_protocol(replay.baseline_predict, table, m)[m]
y = table["loss"][m]; yr = table["year"][m]
d = p - base
print("(1) walk-forward years 5-14, candidate = cand_base with ss_discount 0.5, a_scale 0.9")
print("pooled reference (running rate): gain per deal = %+.6f" % np.mean((base - y) ** 2 - (p - y) ** 2))
ybar = np.array([y[yr == k].mean() for k in yr]); dbar = np.array([d[yr == k].mean() for k in yr])
pw = np.clip(ybar + d - dbar, 0, 1)
print("each year's own loss rate as reference, departures re-centred inside the year: gain per deal = %+.6f" % np.mean((ybar - y) ** 2 - (pw - y) ** 2))
print("share of the variance of d that lies between years: %.3f" % (np.var(dbar) / np.var(d)))
print("yearly mean d:", " ".join(f"{np.mean(d[yr == k]):+.3f}" for k in np.unique(yr)))
print("yearly loss rate minus running rate:", " ".join(f"{np.mean(y[yr == k] - base[yr == k]):+.3f}" for k in np.unique(yr)))
print("corr(yearly mean d, yearly loss rate minus running rate) over 10 years = %+.3f" % np.corrcoef([np.mean(d[yr == k]) for k in np.unique(yr)], [np.mean(y[yr == k] - base[yr == k]) for k in np.unique(yr)])[0, 1])
print()
print("(2) sponsor overdispersion on the 570 resolved deals, against block-CV forecasts (deals not used for fitting)")
s, pc, bc = replay.block_cv(mod.predict, table)
# rebuild alignment: block_cv concatenates folds in block order; recompute sponsor in the same order
blocks = [[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11], [12, 13, 14]]
SP, Y = [], []
for b in blocks:
    t, scored, oy = replay.reindex_for_block(table, b)
    SP.append(t["sponsor"][scored]); Y.append(t["loss"][scored])
sp = np.concatenate(SP); yy = np.concatenate(Y)
chi = 0.0; df = 0; big = []
for sid in np.unique(sp):
    mm = sp == sid
    if mm.sum() >= 4:
        e = pc[mm].sum(); v = np.sum(pc[mm] * (1 - pc[mm])); o = yy[mm].sum()
        chi += (o - e) ** 2 / v; df += 1
        if mm.sum() >= 15: big.append((int(sid), int(mm.sum()), float(o), float(e)))
print("sponsors with >=4 resolved deals: %d ; sum of (observed-expected losses)^2/variance = %.2f (about %d expected with no sponsor effect)" % (df, chi, df))
print("sponsors with >=15 resolved deals (id, n, losses, expected):", [(a, b, c, round(e, 1)) for a, b, c, e in big])
