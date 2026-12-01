"""Seat B.2, stage r1e2: how long a paired test would need to run to confirm the band's dev-size lead over the EMA book.

Inputs are the evaluator's own daily net series of this seat's evaluations (correlation of the two streams, lag-1
autocorrelation of their difference) and the paired deltas already reported by `SW stats sharpe_diff_test`
(r1e2/paired_tests.txt).  Writes the argument files for `SW stats paired_sharpe_slice_length` (r1e2/power/) and
r1e2/t09_power_inputs.txt.  The lengths themselves come from SW stats (r1e2/run_power.sh -> r1e2/t09_power.txt).
"""
import json
import os

import numpy as np

RUN = r"C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-fin-starts-1"
SEAT = RUN + "/groups/B/seat-2"


def series(eid):
    with open(RUN + "/ledger/series/%s.json" % eid, encoding="utf-8") as fh:
        return np.asarray(json.load(fh)["unit_scores"], dtype=np.float64)


# (label, challenger eval, incumbent eval, paired delta at 1x from r1e2/paired_tests.txt, incumbent Sharpe from the evaluator)
CASES = [("band D vs best EMA A (gross 1)", "E000083", "E000082", 0.0679, 3.694711),
         ("band D vs EMA at equal size AsD", "E000083", "E000085", 0.0479, 3.714759),
         ("sized band D07 vs sized EMA A07", "E000088", "E000092", 0.0524, 3.891214),
         ("sized band D07 vs EMA at equal size AsD07", "E000088", "E000089", 0.0474, 3.896222)]
os.makedirs(SEAT + "/r1e2/power", exist_ok=True)
out = ["== t09 inputs for the slice-length question (evaluator series of this seat's own evaluations) =="]
index = []
for i, (label, a, b, delta, inc) in enumerate(CASES):
    xa, xb = series(a), series(b)
    rho = float(np.corrcoef(xa, xb)[0, 1])
    d = xa - xb
    ac1 = float(np.corrcoef(d[1:], d[:-1])[0, 1])
    out.append("%-42s %s vs %s: correlation of the two daily net series %.5f ; lag-1 autocorrelation of their daily difference %+.4f ; paired delta at the actual cost rate %+.4f ; incumbent Sharpe %.4f" % (
        label, a, b, rho, ac1, delta, inc))
    for tag, dd in (("dev-size lead", delta), ("twice the dev-size lead", 2 * delta)):
        name = "case%d_%s" % (i, tag.replace(" ", "_").replace("-", "_"))
        with open(SEAT + "/r1e2/power/%s.json" % name, "w") as fh:
            json.dump({"delta_sr_annual": dd, "correlation": rho, "periods_per_year": 252, "z": 1.645, "power": 0.8, "incumbent_sr_annual": inc}, fh)
        index.append("%s\t%s, %s (delta %.4f, correlation %.5f)" % (name, label, tag, dd, rho))
with open(SEAT + "/r1e2/power/INDEX.txt", "w", newline="\n") as fh:
    fh.write("\n".join(index) + "\n")
txt = "\n".join(out) + "\n"
with open(SEAT + "/r1e2/t09_power_inputs.txt", "w", encoding="utf-8", newline="\n") as fh:
    fh.write(txt)
print(txt)
