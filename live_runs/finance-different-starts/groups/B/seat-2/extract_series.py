"""Seat B.2: copy the daily net returns of this seat's OWN dev evaluations out of the ledger's series files
into plain JSON lists (whole period and each third), so that `SW stats sharpe_diff_test` can read them
with {"@file": ...}.  Usage: python -I extract_series.py E000027 E000029 ...
"""
import json
import sys

RUN = r"C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-fin-starts-1"
SEAT = RUN + "/groups/B/seat-2"

for eid in sys.argv[1:]:
    with open(RUN + "/ledger/series/%s.json" % eid, encoding="utf-8") as fh:
        obj = json.load(fh)
    keys = sorted(obj.keys())
    x = obj["unit_scores"]
    n = len(x)
    assert n == len(obj["unit_ids"]) and obj["unit_ids"][0] == "d00000", (n, obj["unit_ids"][0])
    with open(SEAT + "/series/%s.json" % eid, "w") as fh:
        json.dump(x, fh)
    # the evaluator's thirds: numpy.array_split(net, 3)
    k, r = divmod(n, 3)
    cuts = [0]
    for i in range(3):
        cuts.append(cuts[-1] + k + (1 if i < r else 0))
    for i in range(3):
        with open(SEAT + "/series/%s_t%d.json" % (eid, i + 1), "w") as fh:
            json.dump(x[cuts[i]:cuts[i + 1]], fh)
    print(eid, "keys", keys, "days", n, "thirds", [cuts[i + 1] - cuts[i] for i in range(3)])
