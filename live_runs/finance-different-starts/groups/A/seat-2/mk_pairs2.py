"""Write the keyword-argument files for `swarm stats sharpe_diff_test` for arbitrary windows of two dev series.

usage: mk_pairs2.py <challenger eval id> <incumbent eval id> <label> <lo:hi> [<lo:hi> ...]
Writes pairs/<label>_w<lo>_<hi>.json (days lo .. hi-1), each holding
{"challenger": [...], "incumbent": [...], "periods_per_year": 252}.
The series are the evaluator's daily net returns (the series_file of each dev reply), unchanged.
"""

import json
import os
import sys

RUN = ("C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/"
       "e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-fin-starts-1")
SEAT = RUN + "/groups/A/seat-2"


def series(eval_id):
    with open(RUN + "/ledger/series/" + eval_id + ".json") as fh:
        d = json.load(fh)
    keys = [k for k in d if k != "unit_ids"]
    assert len(keys) == 1, keys
    return d["unit_ids"], d[keys[0]]


def main():
    chal, inc, label = sys.argv[1:4]
    ids_a, a = series(chal)
    ids_b, b = series(inc)
    assert ids_a == ids_b and len(a) == len(b) == 1500, (len(a), len(b))
    os.makedirs(SEAT + "/pairs", exist_ok=True)
    for w in sys.argv[4:]:
        lo, hi = (int(v) for v in w.split(":"))
        assert 0 <= lo < hi <= 1500
        with open(SEAT + "/pairs/%s_w%04d_%04d.json" % (label, lo, hi), "w") as fh:
            json.dump({"challenger": a[lo:hi], "incumbent": b[lo:hi], "periods_per_year": 252}, fh)


main()
