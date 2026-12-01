"""Seat B.2, stage r1e2: the band against the EMA control at a CONSTANT ordinary gross equal to the band's mean.

Replays the two constant-level controls (fullA_ema_g0905.py, fullA_ema_g0634.py), checks the replay against the
evaluator (daily series and Sharpe at every cost multiple), and writes the argument files of the paired tests
(r1e2/pairs4/).  1x = the evaluator's own daily net series; 0x, 2x, 3x = the replayed series re-priced.
Output: r1e2/t12_const_level_check.txt
"""
import json
import math
import os
import sys

import numpy as np

RUN = r"C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-fin-starts-1"
SEAT = RUN + "/groups/B/seat-2"
sys.path.insert(0, SEAT)
import replica as rp  # noqa: E402

COST = 0.0010
X, R = rp.load_data()
npz = np.load(SEAT + "/r1e2/t03_replica_arms.npz")
burst = X[:, :, 5].std(1) > 3.0


def sharpe(x):
    x = np.asarray(x, dtype=np.float64)
    return float(x.mean() / x.std(ddof=1) * math.sqrt(252.0))


ARMS = {"A": "fullA_ema", "D": "fullD_band", "AsD": "fullA_sizedD", "A07": "fullA_ema_g070", "D07": "fullD_band_g070", "AsD07": "fullA_sizedD_g070",
        "A905": "fullA_ema_g0905", "A634": "fullA_ema_g0634"}
rep, ev, eid, reply = {}, {}, {}, {}
out = ["== t12 constant-level controls: replay against the evaluator =="]
for k, f in ARMS.items():
    with open(SEAT + "/r1e2/evals/%s.json" % f, encoding="utf-8") as fh:
        r = json.load(fh)
    reply[k] = r
    eid[k] = r["id"]
    with open(RUN + "/ledger/series/%s.json" % r["id"], encoding="utf-8") as fh:
        ev[k] = np.asarray(json.load(fh)["unit_scores"], dtype=np.float64)
    if k in ("A905", "A634"):
        res = rp.run(rp.load_candidate(SEAT + "/r1e2/cands/%s.py" % f), X, R)
        g, to, expo = res["gross"], res["to"], res["expo"]
        mult = r["diagnostics"]["net_sharpe_at_cost_multiple"]
        out.append("%-5s %s: max |replay 1x daily net - evaluator daily net| = %.2e ; %s ; gross on ordinary days mean %.4f (constant), on burst days %.4f" % (
            k, r["id"], float(np.abs((g - COST * to) - ev[k]).max()),
            " | ".join("%dx replay %.6f evaluator %.6f" % (m, sharpe(g - m * COST * to), mult[str(m)]) for m in (0, 1, 2, 3)), expo[~burst].mean(), expo[burst].mean()))
    else:
        g, to = npz[k + "_gross"], npz[k + "_to"]
        expo = npz[k + "_expo"]
        if k in ("D", "D07", "AsD", "AsD07"):
            out.append("%-5s %s: gross on ordinary days mean %.4f sd %.4f min %.4f max %.4f ; on burst days %.4f" % (
                k, r["id"], expo[~burst].mean(), expo[~burst].std(), expo[~burst].min(), expo[~burst].max(), expo[burst].mean()))
    rep[k] = (g, to)
out.append("evaluator scores: " + " ; ".join("%s %s %.6f turnover %.4f" % (k, eid[k], reply[k]["public_score"], reply[k]["public_metrics"]["turnover"]) for k in ARMS))

TESTS = [("D_vs_A905", "D", "A905", (0, 1, 2, 3), True), ("D07_vs_A634", "D07", "A634", (0, 1, 2, 3), True),
         ("A905_vs_A", "A905", "A", (1,), True), ("A905_vs_AsD", "A905", "AsD", (1,), True),
         ("A634_vs_AsD07", "A634", "AsD07", (1,), False), ("A634_vs_A07", "A634", "A07", (1,), False)]
os.makedirs(SEAT + "/r1e2/pairs4", exist_ok=True)
index = []
cuts = [0, 500, 1000, 1500]
for label, a, b, mults, thirds in TESTS:
    for m in mults:
        if m == 1:
            xa, xb = ev[a], ev[b]
            src = "evaluator series %s vs %s" % (eid[a], eid[b])
        else:
            xa = rep[a][0] - m * COST * rep[a][1]
            xb = rep[b][0] - m * COST * rep[b][1]
            src = "replayed series of %s vs %s re-priced at %dx" % (eid[a], eid[b], m)
        for pn, lo, hi in [("all", 0, 1500)] + ([("t%d" % (i + 1), cuts[i], cuts[i + 1]) for i in range(3)] if (thirds and m in (1, 2)) else []):
            name = "%s__k%d__%s" % (label, m, pn)
            with open(SEAT + "/r1e2/pairs4/%s.json" % name, "w") as fh:
                json.dump({"challenger": [float(v) for v in xa[lo:hi]], "incumbent": [float(v) for v in xb[lo:hi]], "periods_per_year": 252.0}, fh)
            index.append("%s\t%s\t%s" % (name, src, pn))
with open(SEAT + "/r1e2/pairs4/INDEX.txt", "w", newline="\n") as fh:
    fh.write("\n".join(index) + "\n")
txt = "\n".join(out) + "\n"
with open(SEAT + "/r1e2/t12_const_level_check.txt", "w", encoding="utf-8", newline="\n") as fh:
    fh.write(txt)
print(txt)
print(len(index), "argument files written")
