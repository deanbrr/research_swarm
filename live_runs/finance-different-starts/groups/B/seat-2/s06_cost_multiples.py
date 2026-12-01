"""Seat B.2, step 6: the arms re-priced at 0, 2 and 3 times the cost rate, as daily series, for a paired test.

The evaluator's reply gives the full-period Sharpe at each cost multiple but only the 1x daily series.  Here the
candidate files are replayed (replica.py; the replay's 1x daily net equals the evaluator's series exactly, see
s05_daytype.txt) and the daily series  gross - k * 0.0010 * turnover  is written for k = 0, 2, 3, so that
`SW stats sharpe_diff_test` can be run on them.  The full-period Sharpe of each re-priced series is printed next
to the evaluator's own number for the same multiple as a check.  Output: s06_cost_multiples.txt, series/x*_k*.json
"""
import json
import sys

import numpy as np

SEAT = r"C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-fin-starts-1/groups/B/seat-2"
sys.path.insert(0, SEAT)
import replica as rp  # noqa: E402

X, R = rp.load_data()
ARMS = [("A", "armA_ema.py", "evals/armA_ema.json"), ("B", "armB_band.py", "evals/armB_band.json"),
        ("C", "armC_band_overlay.py", "evals/armC_band_overlay.json"), ("Bn", "armB_band_neutral.py", "evals/armB_band_neutral.json")]
out = ["== s06 replayed arms re-priced at multiples of the cost rate (daily series written to series/x<arm>_k<multiple>.json) =="]
for nm, f, ev in ARMS:
    res = rp.run(rp.load_candidate(SEAT + "/" + f), X, R)
    with open(SEAT + "/" + ev, encoding="utf-8") as fh:
        rep = json.load(fh)
    mult = rep["diagnostics"]["net_sharpe_at_cost_multiple"]
    row = []
    for k in (0, 1, 2, 3):
        s = res["gross"] - k * rp.COST * res["to"]
        row.append("%dx replay %.6f evaluator %.6f" % (k, rp.sharpe(s), mult[str(k)]))
        if k != 1:
            with open(SEAT + "/series/x%s_k%d.json" % (nm, k), "w") as fh:
                json.dump([float(v) for v in s], fh)
    out.append("%-3s %s (%s): %s" % (nm, f, rep["id"], " | ".join(row)))
txt = "\n".join(out) + "\n"
with open(SEAT + "/s06_cost_multiples.txt", "w") as fh:
    fh.write(txt)
print(txt)
