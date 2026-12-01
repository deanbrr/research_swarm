"""Seat B.2, stage r1e2: one compact line per paired test, numbers copied from the raw `SW stats sharpe_diff_test`
replies in r1e2/paired_raw.txt (which keeps every reply verbatim).  Output: r1e2/paired_tests.txt
"""
import json

SEAT = r"C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-fin-starts-1/groups/B/seat-2"
NAMES = {
    "A": "A = EMA 2.5 + burst leg, gross 1 (E000082)",
    "D": "D = band 0.50 on EMA(1) target + burst leg, target gross 1 (E000083)",
    "AsD": "AsD = A at D's daily size (E000085)",
    "D07": "D07 = D with ordinary target gross 0.7 (E000088)",
    "AsD07": "AsD07 = A at D07's daily size (E000089)",
    "A07": "A07 = A with ordinary gross 0.7 (E000092)",
    "A150": "A at half-life 1.5 (E000086)",
    "A400": "A at half-life 4 (E000087)",
    "P": "P = product carrier alone, EMA 2.75 + burst leg, gross 1 (E000027, stage r1e1)",
}
rows = []
with open(SEAT + "/r1e2/paired_raw.txt", encoding="utf-8") as fh:
    for ln in fh:
        ln = ln.rstrip("\n")
        if not ln:
            continue
        name, src, js = ln.split("\t", 2)
        label, k, period = name.split("__")
        r = json.loads(js)["result"]
        rows.append((label, int(k[1:]), period, r, src))
out = ["== paired sharpe_diff_test (SW stats, method ewc, periods_per_year 252) on seat B.2's own dev evaluations ==",
       "1x = the evaluator's own daily net series; 0x, 2x, 3x = the replayed series re-priced (replay == evaluator, r1e2/t04_pairs_check.txt)",
       "arms: " + " ; ".join(NAMES[k] for k in ("A", "D", "AsD", "A07", "D07", "AsD07", "A150", "A400", "P")), ""]
seen = []
for label, k, period, r, src in rows:
    if label not in seen:
        seen.append(label)
for label in seen:
    a, b = label.split("_vs_")
    out.append("-- %s against %s --" % (a, b))
    for lab, k, period, r, src in rows:
        if lab != label:
            continue
        out.append("%-13s cost %dx period %-3s: delta %+.4f se %.4f z %+.2f p_one_sided %.4f | challenger %.4f incumbent %.4f | n %d" % (
            label, k, period, r["delta"], r["se"], r["z"], r["p_one_sided"], r["challenger"], r["incumbent"], r["n"]))
    out.append("")
txt = "\n".join(out)
with open(SEAT + "/r1e2/paired_tests.txt", "w", encoding="utf-8", newline="\n") as fh:
    fh.write(txt)
print(txt)
