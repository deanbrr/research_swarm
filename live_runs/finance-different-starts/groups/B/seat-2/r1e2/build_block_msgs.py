"""Seat B.2, stage r1e2: write the two block-split fact messages, taking the quotes verbatim from the artifact."""
import json

RUN = r"C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-fin-starts-1"
SEAT = RUN + "/groups/B/seat-2"
ART = "groups/B/seat-2/r1e2/facts/G3_lag_audit_and_blocks.txt"
lines = open(RUN + "/" + ART, encoding="utf-8").read().split("\n")


def pick(*needles):
    hits = [ln for ln in lines if all(n in ln for n in needles)]
    assert len(hits) == 1, (needles, len(hits))
    return hits[0].strip()


CMD = ("from the run directory: uv run --no-project --python 3.12 --with numpy python -I groups/B/seat-2/r1e2/t07_lag_audit.py ; "
       "then SW stats sharpe_diff_test --file on each file of groups/B/seat-2/r1e2/pairs2 (r1e2/run_pairs2.sh) and "
       "python -I groups/B/seat-2/r1e2/t08_compact_pairs2.py ; the artifact is the two outputs one after the other")

m5 = {
    "kind": "fact", "author": "B.2", "round": 1,
    "subtask": "Where in the dev period does group B's merged two-level book earn its net return, by 250-day block and kind of day, and how much does the carrier contribute in the last 250 days, the stretch next to the held-out data?",
    "result": ("Split of the evaluator's own daily net series of this seat's copy of the merged two-level book (E000092: one EMA of half-life 2.5 on 5.1 x f03 + 5.8 x f07*f10, "
               "f05 burst leg, ordinary gross 0.7, burst gross 1; behaviour twin of the book of the selection look M000091). By 250-day block, Sharpe of the block: 3.772, 3.658, "
               "4.276, 5.224, 3.942, 2.494. Mean net bp a day on the ordinary days that do not follow a burst, which is the carrier at gross 0.7: +4.93, +5.15, +5.57, +8.75, +7.18, "
               "+2.44 (224, 220, 222, 226, 232, 212 days). On burst days: +55.43, +44.17, +68.01, +41.48, +46.99, +40.33 (13, 16, 14, 12, 9, 20 days). On the day after a burst: "
               "-5.53, -12.55, -5.60, -5.30, -6.82, -7.71. Share of the block's net return earned on those ordinary days: 0.63, 0.68, 0.59, 0.82, 0.82, 0.44. So in the last 250 "
               "dev days the carrier earns under half of what it earns in any earlier block (+2.44 against +4.93 to +8.75 bp a day), while the burst leg is just under its earlier "
               "range (+40.33 against +41.48 to +68.01) with more events (20 against 9 to 16), and for the only time the burst events earn more than half of the block's return. "
               "Both parts are positive in every block. This is the book-level counterpart of the scout's late-dev weakening of f03 (IC +0.007 in days 1250-1499, M000007) and of "
               "f07*f10 (IC +0.003 in the last 250 days, M000006). It bears on two things the dev totals do not show: what the ordinary book is worth going into the held-out "
               "period, where seat B.1's sizing arithmetic (M000089) depends on it, and how much of a 355-day score rests on about 20 burst events. Descriptions of the "
               "evaluator's series, not new scores; dev only; the kinds of day come from the feature panel alone (burst day: cross-sectional sd of f05 above 3)."),
    "rationale": ("E000092 is this seat's evaluation whose daily series is split; M000091 is seat B.1's selection look of the twin book (M000074 its dev result). M000007 and M000006 "
                  "are the scout's facts on the weakening of f03 and of f07*f10 at the end of dev; M000089 is seat B.1's what-if on the sizing gain when the two kinds of day "
                  "change their returns; M000073 gives the same split by third for B.1's gross-1 book. Computed by r1e2/t07_lag_audit.py from ledger/series of this seat's own "
                  "evaluations."),
    "refs": ["E000092", "M000091", "M000074", "M000007", "M000006", "M000089", "M000073"],
    "evidence": {"artifact": ART, "command": CMD,
                 "quotes": [pick("days    0- 249: block Sharpe"), pick("days  750- 999: block Sharpe"), pick("days 1000-1249: block Sharpe"), pick("days 1250-1499: block Sharpe")]},
    "tags": ["merged-carrier", "two-level", "sub-periods", "carrier", "burst-days", "late-dev", "no-f01", "stability"],
}

m6 = {
    "kind": "fact", "author": "B.2", "round": 1,
    "subtask": "Does the no-trade band's lead over the EMA book on group B's merged carrier track the strength of the carrier across 250-day blocks of dev, as it would if the band were a hedge against a weakening carrier?",
    "result": ("Not cleanly. By 250-day block, difference of the block Sharpe ratios of the evaluator's daily series, band (E000083) minus best-EMA book (E000082), both at target "
               "gross 1: -0.136, +0.089, +0.096, -0.106, +0.256, +0.223; the same for the sized pair (E000088 minus E000092): -0.144, +0.074, +0.071, -0.121, +0.249, +0.203. Mean "
               "net return of the EMA book on ordinary days that do not follow a burst, same blocks: +7.05, +7.36, +7.96, +12.50, +10.26, +3.48 bp a day. The band's largest lead "
               "is in days 1000-1249, where the carrier is the second strongest of the six blocks (+10.26), and its second largest in days 1250-1499, where the carrier is weakest "
               "(+3.48); it is behind in the strongest block (750-999, +12.50) and also in the first block, where the carrier is the second weakest (+7.05). Four of six blocks are "
               "positive in both pairs. So 'the lead comes from the last third' (M000081, M000094) is two blocks with opposite carrier strength, and six blocks show no "
               "dose-response between a weak carrier and the band's lead. What does show one is the cost rate: band against best EMA z -1.90, +0.95, +3.85, +6.75 at 0, 1, 2, 3 "
               "times the cost rate (M000094). Scaled from the paired standard error of a 500-day third (0.13 to 0.15, M000094), a 250-day block difference has a standard error "
               "near 0.2, so no single block is distinguishable from zero and this split cannot carry a claim in either direction. Descriptions of the evaluator's series, not new "
               "scores; dev only."),
    "rationale": ("E000083 and E000082 are the band and the best-EMA book at target gross 1, E000088 and E000092 the sized pair; all four are this seat's evaluations. M000094 is "
                  "the kill-rule test of the band on this carrier with the paired tests by third and by cost multiple; M000081 is seat B.1's run of the same band, which reports "
                  "that the lead comes from the last third; M000065 is the conjecture tested. Computed by r1e2/t07_lag_audit.py from ledger/series of this seat's own evaluations."),
    "refs": ["E000083", "E000082", "E000088", "E000092", "M000094", "M000081", "M000065"],
    "evidence": {"artifact": ART, "command": CMD,
                 "quotes": [pick("days    0- 249: D - A"), pick("days  750- 999: D - A"), pick("days 1000-1249: D - A"), pick("days 1250-1499: D - A")]},
    "tags": ["no-trade-band", "merged-carrier", "sub-periods", "carrier-strength", "ema", "no-f01", "m000065"],
}
for name, m in (("n5_blocks_fact.json", m5), ("n6_band_by_block_fact.json", m6)):
    with open(SEAT + "/r1e2/msgs/" + name, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(m, fh, indent=1, ensure_ascii=False)
    print(name, {k: len(m[k]) for k in ("subtask", "result", "rationale")})
    for q in m["evidence"]["quotes"]:
        print("   ", len(q), q)
