"""Seat B.2, stage r1e2: argument files for the paired tests of the burst leg's contribution on the merged carrier
(evaluator series of this seat's own evaluations).  Writes r1e2/pairs3/ and its INDEX.txt."""
import json
import os

RUN = r"C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-fin-starts-1"
SEAT = RUN + "/groups/B/seat-2"


def series(eid):
    with open(RUN + "/ledger/series/%s.json" % eid, encoding="utf-8") as fh:
        obj = json.load(fh)
    assert obj["unit_ids"][0] == "d00000" and len(obj["unit_scores"]) == 1500
    return obj["unit_scores"]


os.makedirs(SEAT + "/r1e2/pairs3", exist_ok=True)
index = []
cuts = [0, 500, 1000, 1500]
for label, a, b in (("A_vs_CARRIER", "E000082", "E000101"), ("A07_vs_CARRIER", "E000092", "E000101"), ("LAG_vs_CARRIER", "E000099", "E000101")):
    xa, xb = series(a), series(b)
    for pn, lo, hi in [("all", 0, 1500)] + [("t%d" % (i + 1), cuts[i], cuts[i + 1]) for i in range(3)]:
        name = "%s__k1__%s" % (label, pn)
        with open(SEAT + "/r1e2/pairs3/%s.json" % name, "w") as fh:
            json.dump({"challenger": xa[lo:hi], "incumbent": xb[lo:hi], "periods_per_year": 252.0}, fh)
        index.append("%s\tevaluator series %s vs %s\t%s" % (name, a, b, pn))
with open(SEAT + "/r1e2/pairs3/INDEX.txt", "w", newline="\n") as fh:
    fh.write("\n".join(index) + "\n")
print(len(index), "argument files written")
