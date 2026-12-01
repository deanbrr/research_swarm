"""Seat B.2, step 5: where the arms differ, by type of day (burst day / the day after / every other day).

Net returns are the EVALUATOR's own daily series of this seat's dev evaluations (ledger series files, copied to
series/ by extract_series.py).  Weights (turnover, gross exposure) come from replaying the candidate files
with replica.py; the replay is checked against the evaluator's series day by day and printed.
Burst day: cross-sectional sd of f05 above 3 (M000005).  Output: s05_daytype.txt
"""
import json
import sys

import numpy as np

SEAT = r"C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-fin-starts-1/groups/B/seat-2"
sys.path.insert(0, SEAT)
import replica as rp  # noqa: E402

X, R = rp.load_data()
T = X.shape[0]
burst = X[:, :, 5].std(1) > 3.0
after = np.r_[False, burst[:-1]] & ~burst
other = ~burst & ~after
ARMS = [("A  EMA 2.75 + one-day burst leg", "armA_ema.py", "E000027"),
        ("B  one band 0.50 (as specified)", "armB_band.py", "E000029"),
        ("C  band on slow + one-day burst leg", "armC_band_overlay.py", "E000039"),
        ("Bn one band 0.50, dollar neutral", "armB_band_neutral.py", "E000044"),
        ("A at B's daily size", "armA_sizedB.py", "E000038")]
out = ["== s05 the arms by type of day: %d burst days, %d days after a burst day, %d other days (public dev split) ==" % (burst.sum(), after.sum(), other.sum()),
       "net return = the evaluator's own daily series of each evaluation; turnover and gross exposure = replay of the candidate file"]
rows = {}
for nm, f, eid in ARMS:
    with open(SEAT + "/series/%s.json" % eid) as fh:
        net = np.array(json.load(fh))
    res = rp.run(rp.load_candidate(SEAT + "/" + f), X, R)
    rows[nm] = (net, res)
    out.append("%-36s %s: max |replayed daily net - evaluator's daily net| = %.2e" % (nm, eid, np.abs(res["net"] - net).max()))
out.append("")
out.append("sum of the evaluator's daily net return in bp (and bp per day of that type), by type of day")
out.append("%-36s %22s %22s %22s %12s" % ("arm", "burst days", "day after", "other days", "all days"))
for nm, (net, res) in rows.items():
    out.append("%-36s %12.1f (%+7.2f) %12.1f (%+7.2f) %12.1f (%+7.2f) %12.1f" % (
        nm, 1e4 * net[burst].sum(), 1e4 * net[burst].mean(), 1e4 * net[after].sum(), 1e4 * net[after].mean(),
        1e4 * net[other].sum(), 1e4 * net[other].mean(), 1e4 * net.sum()))
out.append("")
out.append("share of the sum of squared daily net returns (the variance the score divides by), by type of day")
for nm, (net, res) in rows.items():
    ss = (net ** 2).sum()
    out.append("%-36s burst %.4f  day after %.4f  other %.4f" % (nm, (net[burst] ** 2).sum() / ss, (net[after] ** 2).sum() / ss, (net[other] ** 2).sum() / ss))
out.append("")
out.append("replayed weights: mean turnover per day and mean gross exposure, by type of day")
for nm, (net, res) in rows.items():
    out.append("%-36s turnover: burst %.4f  day after %.4f  other %.4f  all %.4f | gross exposure: burst %.4f  day after %.4f  other %.4f  all %.4f" % (
        nm, res["to"][burst].mean(), res["to"][after].mean(), res["to"][other].mean(), res["to"].mean(),
        res["expo"][burst].mean(), res["expo"][after].mean(), res["expo"][other].mean(), res["expo"].mean()))
out.append("")
out.append("replayed cost in bp summed over the days of each type (10 bp x turnover)")
for nm, (net, res) in rows.items():
    out.append("%-36s burst %8.1f  day after %8.1f  other %8.1f  all %8.1f" % (
        nm, 10 * res["to"][burst].sum(), 10 * res["to"][after].sum(), 10 * res["to"][other].sum(), 10 * res["to"].sum()))
out.append("")
out.append("by third of the period (days 0-499, 500-999, 1000-1499): sum of the evaluator's daily net return in bp on burst days plus days after, and on other days")
for nm, (net, res) in rows.items():
    ba = burst | after
    parts = []
    for lo in (0, 500, 1000):
        sl = slice(lo, lo + 500)
        parts.append("burst+after %7.1f (%d days) other %7.1f" % (1e4 * net[sl][ba[sl]].sum(), int(ba[sl].sum()), 1e4 * net[sl][other[sl]].sum()))
    out.append("%-36s %s" % (nm, " | ".join(parts)))
out.append("")
txt = "\n".join(out) + "\n"
with open(SEAT + "/s05_daytype.txt", "w") as fh:
    fh.write(txt)
print(txt)
