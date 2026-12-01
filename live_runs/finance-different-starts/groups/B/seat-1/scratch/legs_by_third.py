"""Seat B.1: the charter's stop rule asks whether the carrier and the burst leg each pay after costs in at
least two of three thirds. Split the EVALUATOR's daily net series by kind of day and by third.
No new score is computed for any candidate: these are means of the evaluator's own daily net returns
(ledger/series/<id>.json) over subsets of days, with a t-statistic.

usage: uv run --with numpy python legs_by_third.py E000010 E000011 E000025
"""
import json
import pathlib
import sys

import numpy as np

RUN = pathlib.Path(__file__).resolve().parents[4]
DATA = r"C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/fin-problem/data/public/train.npz"
X = np.load(DATA)["features"].astype(np.float64)
s5 = X[:, :, 5].std(1)
burst = s5 > 3.0
after = np.r_[False, burst[:-1]] & ~burst
plain = ~burst & ~after
event = burst | after          # the burst day and the day that pays the way out

for eid in sys.argv[1:]:
    ev = 1e4 * np.array(json.loads((RUN / "ledger" / "series" / (eid + ".json")).read_text())["unit_scores"], dtype=float)
    print("== %s: evaluator daily net returns (bp) by kind of day and by third of the dev period ==" % eid)
    for nm, mk in (("carrier days (ordinary, not after a burst)", plain), ("burst days", burst), ("day after a burst", after), ("burst event (burst day + day after)", event)):
        parts = []
        for i in range(3):
            sl = slice(i * 500, (i + 1) * 500)
            x = ev[sl][mk[sl]]
            parts.append("third%d n=%d mean=%+.2f t=%+.2f sum=%+.0f" % (i + 1, len(x), x.mean(), x.mean() / (x.std(ddof=1) / np.sqrt(len(x))), x.sum()))
        x = ev[mk]
        print("%-44s all n=%d mean=%+.2f t=%+.2f sum=%+.0f | %s" % (nm, len(x), x.mean(), x.mean() / (x.std(ddof=1) / np.sqrt(len(x))), x.sum(), " | ".join(parts)))
    print("share of the total net return earned on burst events: %.3f (on %.3f of the days)" % (ev[event].sum() / ev.sum(), event.mean()))
