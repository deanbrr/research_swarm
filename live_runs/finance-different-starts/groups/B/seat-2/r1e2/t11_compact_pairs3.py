"""Seat B.2, stage r1e2: one compact line per paired test of the lag audit (raw replies in r1e2/paired_raw3.txt)."""
import json
SEAT = r"C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-fin-starts-1/groups/B/seat-2"
out = ["== paired sharpe_diff_test (SW stats, ewc, periods_per_year 252) of the burst leg on the merged carrier, evaluator series, actual cost rate =="]
with open(SEAT + "/r1e2/paired_raw3.txt", encoding="utf-8") as fh:
    for ln in fh:
        ln = ln.rstrip("\n")
        if not ln:
            continue
        name, src, js = ln.split("\t", 2)
        label, k, period = name.split("__")
        r = json.loads(js)["result"]
        out.append("%-12s period %-3s (%s): delta %+.4f se %.4f z %+.2f p_one_sided %.4f | challenger %.4f incumbent %.4f" % (
            label, period, src, r["delta"], r["se"], r["z"], r["p_one_sided"], r["challenger"], r["incumbent"]))
txt = "\n".join(out) + "\n"
with open(SEAT + "/r1e2/paired_tests3.txt", "w", encoding="utf-8", newline="\n") as fh:
    fh.write(txt)
print(txt)
