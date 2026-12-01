"""Check that each number the digest attributes to a message is in that message's text (result/rationale/verdict)
or in its host-written evidence.  Prints one line per check; exits 1 if any is missing."""
import json
import sys

doc = json.load(open(sys.argv[1], encoding="utf-8"))
by_id = {m["id"]: m for m in doc["messages"]}


def blob(mid):
    m = by_id[mid]
    return " ".join([m.get("subtask") or "", m.get("result") or "", m.get("rationale") or "",
                     json.dumps(m.get("evidence") or {}, ensure_ascii=False)])


checks = [
    # standing / table (host-written scores are checked separately below)
    ("M000014", "0.42311"), ("M000014", "0.2671"),
    ("M000110", "no gain (z 0.62)"), ("M000111", "no gain (z -0.16)"), ("M000112", "no gain (z 0.70)"),
    ("M000113", "no gain (z 0.12)"), ("M000114", "no gain (z -0.64)"), ("M000116", "no gain (z -1.00)"),
    ("M000117", "no gain (z -1.38)"),
    ("M000091", "'one bucket above' is not a measured difference"),
    # facts
    ("M000001", "7-9% of days"), ("M000001", "float16"),
    ("M000002", "exactly one common factor"), ("M000002", "No lead-lag"),
    ("M000004", "f01 +0.058"), ("M000004", "f05 +0.037"), ("M000004", "f03 +0.025"), ("M000004", "+0.70"),
    ("M000006", "+0.027"), ("M000006", "66 pairs and the 12 squares"),
    ("M000003", "f01 0.948"), ("M000003", "f03 0.896"), ("M000003", "f04 and f05 are serially independent"),
    ("M000005", "84 of the 1500 days"), ("M000005", "+0.263 on burst days"), ("M000005", "88%"),
    ("M000008", "costs about 80% of f05"), ("M000008", "f01 0.055 instead of 0.058"),
    ("M000007", "+0.007 in days 1250-1499"), ("M000007", "+0.032 then +0.003"), ("M000007", "I picked the last 250 days after looking"),
    ("M000016", "delta +4.4676"), ("M000028", "paired +4.173"), ("M000080", "+5.0433"), ("M000015", "delta +4.0274"),
    ("M000018", "delta +4.2071"), ("M000087", "5.0291"), ("M000040", "15 positive blocks of 15"),
    ("M000017", "the flat range is 2 to 4 days"), ("M000035", "Flat over 2-4 days"), ("M000071", "flat over 2-4 days"),
    ("M000071", "4 at twice and three times it"), ("M000084", "4 leads 3 by 1.35"),
    ("M000032", "0.15892"), ("M000032", "2.1884"), ("M000014", "2.2414"),
    ("M000131", "+0.9375 and +1.0585"), ("M000131", "above one paired se in all five 355-day windows"),
    ("M000031", "+0.1455 (se 0.1090"), ("M000061", "+0.2098 (se 0.0888"), ("M000068", "+0.3164 (se 0.1118"),
    ("M000025", "delta +0.261, se 0.038"), ("M000074", "delta +0.196, se 0.034"), ("M000034", "the same 17 digits"),
    ("M000033", "The measured maximum is therefore at 0.2 to 0.3"), ("M000033", "active_fraction 0.056"),
    ("M000077", "g = 0.4: 3.999"), ("M000077", "active_fraction 0.056"),
    ("M000089", "0.375"), ("M000089", "hypothetical, not scores"),
    ("M000108", "+0.5922, se 0.1188"), ("M000108", "0.8971 BELOW the carrier alone (se 0.2082"),
    ("M000130", "burst days earn 37.0% of the dev net return"), ("M000103", "paired -1.6860, se 0.2490"),
    ("M000104", "+4.93, +5.15, +5.57, +8.75, +7.18, +2.44"), ("M000078", "+1.50 +1.98 +2.29 +2.34 +2.19 +0.26"),
    ("M000094", "+0.0679, se 0.0716"), ("M000109", "+0.0083, se 0.0705"), ("M000109", "+0.2202, se 0.0692"),
    ("M000098", "+0.022, se 0.077"), ("M000106", "15008 days"),
    ("M000027", "behaviour twin with correlation 1.0"), ("M000067", "behaviour twin with correlation 1.0"),
    ("M000081", "behaviour twin of seat B.2's candidate 6546e3aa6e9f"), ("M000107", "correlation 0.99878"),
    # dead ends
    ("M000088", "t=1499 +12.10, +0.57"), ("M000066", "Both fail"), ("M000092", "beats_incumbent_by_one_paired_se = false"),
    ("M000019", "-0.1576, se 0.0693"), ("M000029", "+0.0733 (se 0.0579"), ("M000029", "-0.0219"),
    ("M000036", "+0.2818 (se 0.1579"), ("M000036", "+0.9720"), ("M000037", "+0.0400 (se 0.0469"),
    ("M000085", "+0.1135 (se 0.0597"), ("M000085", "behind in all six cells"),
    ("M000102", "+0.1533 (se 0.0950"), ("M000102", "0.2099"), ("M000076", "0.1204"), ("M000076", "0.0488"),
    ("M000026", "delta -0.037, se 0.040"), ("M000075", "delta +0.025, se 0.056"), ("M000075", "about 0.02 Sharpe points"),
    ("M000030", "Not interior"), ("M000077", "no interior optimum above 0.5"),
    ("M000051", "-0.0355, se 0.0745"), ("M000051", "at 2 and 3 times the cost rate B is ahead of C"),
    ("M000094", "ahead in one third of three"), ("M000094", "Clause 2 holds"),
    # methods
    ("M000039", "6.9e-18"), ("M000045", "5.2e-18"), ("M000095", "+5.07% predicted, +4.86% measured"),
    # conflicts
    ("M000005", "+0.016 (t=+1.0)"), ("M000134", "+2.15 (se 1.12, t=+1.93)"), ("M000134", "44%"),
    ("M000133", "f03 8.35 (p=0.50)"), ("M000100", "+0.87 bp per unit z (se 1.71)"), ("M000100", "+5.42 bp per unit z (se 0.84)"),
    ("M000082", "above the incumbent in all three"),
    # withdrawn
    ("M000109", "88%"), ("M000097", "30%"), ("M000133", "the middle six deciles are flat"),
    ("M000136", "-2.61 at day 1171 and -2.93 at day 1239"), ("M000108", "about 0.8"), ("M000108", "about 0.75"),
    ("M000103", "1.54"),
    # shared gaps
    ("M000096", "cands/m_twostate_g070 against cands/m_armA_norm"), ("M000130", "R2 0.949"), ("M000131", "correlates 0.84"),
    ("M000076", "3.617"), ("M000100", "3.643"), ("M000109", "+0.0479"), ("M000130", "PROBLEM.md's statement"),
    ("M000099", "standard normal quantiles of the ranks"), ("M000084", "6.661e-16"),
    ("M000089", "5.6% of days"),
]
bad = 0
for mid, needle in checks:
    ok = needle in blob(mid)
    if not ok:
        bad += 1
    print("%s  %s  %r" % ("ok     " if ok else "MISSING", mid, needle))
print("checks:", len(checks), "missing:", bad)

print()
print("host-written scores of the candidates in section 2:")
for mid in ("M000074", "M000091", "M000021", "M000043", "M000024", "M000060", "M000068", "M000072", "M000016", "M000022",
            "M000080", "M000092", "M000028", "M000050", "M000073", "M000020", "M000025", "M000032", "M000048", "M000014"):
    ev = by_id[mid]["evidence"]
    print("  %s %-9s cand=%s score=%.4f health_ok=%s status=%s" % (
        mid, ev.get("split"), ev.get("cand_id"), ev.get("score"), ev.get("health_ok"), by_id[mid]["status"]))
sys.exit(1 if bad else 0)
