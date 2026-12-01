"""Write the keyword-argument files for `swarm stats sharpe_diff_test` from two dev series files.

usage: mk_pairs.py <challenger eval id> <incumbent eval id> <label>
Writes pairs/<label>_<part>.json for part in: all (days 0-1499), third1..third3 (500 days each) and
b0250, b0500, b0750, b1000, b1250 (the 250 days starting at that day), each holding
{"challenger": [...], "incumbent": [...], "periods_per_year": 252}.
The series are the evaluator's daily net returns (ledger/series/<eval id>.json), unchanged.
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
    cuts = {"all": (0, 1500), "third1": (0, 500), "third2": (500, 1000), "third3": (1000, 1500)}
    for lo in (250, 500, 750, 1000, 1250):
        cuts["b%04d" % lo] = (lo, lo + 250)
    for name, (lo, hi) in cuts.items():
        with open(SEAT + "/pairs/%s_%s.json" % (label, name), "w") as fh:
            json.dump({"challenger": a[lo:hi], "incumbent": b[lo:hi], "periods_per_year": 252}, fh)
    print("wrote pairs/%s_{%s}.json  (%s vs %s)" % (label, ",".join(cuts), chal, inc))


main()
