"""Seat B.2, stage r1e2: argument files for `SW stats sharpe_diff_test` on this seat's OWN dev evaluations.

At the actual cost rate (1x) the series are the evaluator's own daily net returns (ledger/series/<eval id>.json of
this seat's evaluations).  At 0x, 2x and 3x the evaluator returns only the full-period Sharpe, so the daily series
gross - k * 0.0010 * turnover comes from this seat's replay of the same candidate file (r1e2/t03_replica_arms.npz);
the replay is checked here against the evaluator twice: its 1x daily series against the evaluator's series (max
absolute difference) and its Sharpe at every multiple against the evaluator's own diagnostics.
Writes r1e2/pairs/<label>__<period>.json and r1e2/pairs/INDEX.txt ; prints the checks (r1e2/t04_pairs_check.txt).
Usage: python -I r1e2/t04_pairs.py
"""
import json
import math
import os

import numpy as np

RUN = r"C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-fin-starts-1"
SEAT = RUN + "/groups/B/seat-2"
COST = 0.0010

# arm key -> (reply file in r1e2/evals or evals, key in the replay npz or None)
ARMS = {
    "A": ("r1e2/evals/fullA_ema.json", "A"),
    "D": ("r1e2/evals/fullD_band.json", "D"),
    "AsD": ("r1e2/evals/fullA_sizedD.json", "AsD"),
    "D07": ("r1e2/evals/fullD_band_g070.json", "D07"),
    "AsD07": ("r1e2/evals/fullA_sizedD_g070.json", "AsD07"),
    "A150": ("r1e2/evals/fullA_ema_hl150.json", None),
    "A400": ("r1e2/evals/fullA_ema_hl400.json", None),
    "P": ("evals/armA_ema.json", None),          # r1e1: product carrier alone, EMA 2.75 + burst leg, gross 1 (E000027)
}
for extra_key, extra_file in (("A07", "r1e2/evals/fullA_ema_g070.json"),):
    if os.path.exists(SEAT + "/" + extra_file):
        ARMS[extra_key] = (extra_file, "A07")

# (label, challenger, incumbent, cost multiples, with thirds)
TESTS = [
    ("D_vs_A", "D", "A", (0, 1, 2, 3), True),
    ("D_vs_AsD", "D", "AsD", (0, 1, 2, 3), True),
    ("D07_vs_AsD07", "D07", "AsD07", (0, 1, 2, 3), True),
    ("AsD_vs_A", "AsD", "A", (1,), True),
    ("D07_vs_D", "D07", "D", (1,), True),
    ("A_vs_A150", "A", "A150", (1,), False),
    ("A_vs_A400", "A", "A400", (1,), False),
    ("A_vs_P", "A", "P", (1,), True),
]
if "A07" in ARMS:
    TESTS += [("A07_vs_A", "A07", "A", (1,), True), ("D07_vs_A07", "D07", "A07", (0, 1, 2, 3), True)]


def sharpe(x):
    x = np.asarray(x, dtype=np.float64)
    return float(x.mean() / x.std(ddof=1) * math.sqrt(252.0))


npz = np.load(SEAT + "/r1e2/t03_replica_arms.npz")
reply, ev_series, rep = {}, {}, {}
check = ["== t04 checks of the replayed series against the evaluator (this seat's own evaluations) =="]
for k, (f, key) in ARMS.items():
    with open(SEAT + "/" + f, encoding="utf-8") as fh:
        r = json.load(fh)
    reply[k] = r
    with open(RUN + "/ledger/series/%s.json" % r["id"], encoding="utf-8") as fh:
        obj = json.load(fh)
    assert r["seat"] == "B.2" and obj["unit_ids"][0] == "d00000" and len(obj["unit_scores"]) == 1500
    ev_series[k] = np.asarray(obj["unit_scores"], dtype=np.float64)
    if key is not None and (key + "_gross") in npz:
        g, to = npz[key + "_gross"], npz[key + "_to"]
        rep[k] = (g, to)
        mult = r["diagnostics"]["net_sharpe_at_cost_multiple"]
        row = " | ".join("%dx replay %.9f evaluator %.9f" % (m, sharpe(g - m * COST * to), mult[str(m)]) for m in (0, 1, 2, 3))
        check.append("%-6s %s: max |replay 1x daily net - evaluator daily net| = %.2e ; replay turnover %.12f evaluator %.12f ; %s" % (
            k, r["id"], float(np.abs((g - COST * to) - ev_series[k]).max()), float(to.mean()), r["public_metrics"]["turnover"], row))
    else:
        check.append("%-6s %s: evaluator series only (1x)" % (k, r["id"]))

os.makedirs(SEAT + "/r1e2/pairs", exist_ok=True)
index = []
cuts = [0, 500, 1000, 1500]
for label, a, b, mults, thirds in TESTS:
    for m in mults:
        if m == 1:
            xa, xb = ev_series[a], ev_series[b]
            src = "evaluator series %s vs %s" % (reply[a]["id"], reply[b]["id"])
        else:
            xa = rep[a][0] - m * COST * rep[a][1]
            xb = rep[b][0] - m * COST * rep[b][1]
            src = "replayed series of %s vs %s re-priced at %dx" % (reply[a]["id"], reply[b]["id"], m)
        periods = [("all", 0, 1500)] + ([("t%d" % (i + 1), cuts[i], cuts[i + 1]) for i in range(3)] if thirds else [])
        for pn, lo, hi in periods:
            name = "%s__k%d__%s" % (label, m, pn)
            with open(SEAT + "/r1e2/pairs/%s.json" % name, "w") as fh:
                json.dump({"challenger": [float(v) for v in xa[lo:hi]], "incumbent": [float(v) for v in xb[lo:hi]], "periods_per_year": 252.0}, fh)
            index.append("%s\t%s\t%s" % (name, src, pn))
with open(SEAT + "/r1e2/pairs/INDEX.txt", "w", newline="\n") as fh:
    fh.write("\n".join(index) + "\n")
txt = "\n".join(check) + "\n"
with open(SEAT + "/r1e2/t04_pairs_check.txt", "w", newline="\n") as fh:
    fh.write(txt)
print(txt)
print(len(index), "argument files written")
