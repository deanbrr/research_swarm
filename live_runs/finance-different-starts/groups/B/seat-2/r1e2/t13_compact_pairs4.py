"""Seat B.2, stage r1e2: one compact line per paired test of the constant-level control (raw replies: r1e2/paired_raw4.txt)."""
import json
SEAT = r"C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-fin-starts-1/groups/B/seat-2"
out = ["== paired sharpe_diff_test (SW stats, ewc, periods_per_year 252): the band against the EMA book at a constant ordinary gross equal to the band's mean ==",
       "arms: D band E000083 (ordinary gross mean 0.905) ; A905 best-EMA book at constant ordinary gross 0.905 E000102 ; D07 sized band E000088 (ordinary mean 0.634) ; A634 best-EMA book at constant ordinary gross 0.634 E000103 ; A best-EMA book at gross 1 E000082 ; AsD the EMA book at D's DAILY gross E000085 ; AsD07 the same for D07 E000089 ; A07 best-EMA book at ordinary gross 0.7 E000092",
       "1x = the evaluator's own daily net series ; 0x, 2x, 3x = replayed series re-priced (replay == evaluator, r1e2/t12_const_level_check.txt)"]
with open(SEAT + "/r1e2/paired_raw4.txt", encoding="utf-8") as fh:
    for ln in fh:
        ln = ln.rstrip("\n")
        if not ln:
            continue
        name, src, js = ln.split("\t", 2)
        label, k, period = name.split("__")
        r = json.loads(js)["result"]
        out.append("%-13s cost %sx period %-3s: delta %+.4f se %.4f z %+.2f p_one_sided %.4f | challenger %.4f incumbent %.4f" % (
            label, k[1:], period, r["delta"], r["se"], r["z"], r["p_one_sided"], r["challenger"], r["incumbent"]))
txt = "\n".join(out) + "\n"
with open(SEAT + "/r1e2/paired_tests4.txt", "w", encoding="utf-8", newline="\n") as fh:
    fh.write(txt)
print(txt)
