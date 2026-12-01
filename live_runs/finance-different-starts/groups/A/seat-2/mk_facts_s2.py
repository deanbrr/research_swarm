"""Assemble the stage r1e2 fact files of seat A.2 from saved tool outputs (values copied, never recomputed).

  facts/A2_s2_learned_tests.txt  dev evaluations and paired tests of the learned-slope rule (no break)
  facts/A2_s2_break_tests.txt    the synthetic-break evaluations and their windowed paired tests

Sources: evals/*.json (replies of `swarm eval`), out/paired_tests.txt and out/paired_tests_s2.txt (one line per
reply of `swarm stats sharpe_diff_test`, written by paired.sh / paired2.sh), out/prebreak_equality.txt.
Does NOT touch the stage r1e1 fact files.
"""

import json
import re

SEAT = ("C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/"
        "e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-fin-starts-1/groups/A/seat-2")
NL = chr(10)


def eval_line(fname, what):
    d = json.load(open(SEAT + "/evals/" + fname))
    m, g = d["public_metrics"], d["diagnostics"]
    c = g["net_sharpe_at_cost_multiple"]
    th = g["net_sharpe_by_third"]
    return ("%s %s: %s | net_sharpe=%.4f se=%.4f gross_sharpe=%.4f turnover=%.5f active_fraction=%.4f "
            "net_at_cost_x0/x1/x2/x3=%.4f/%.4f/%.4f/%.4f by_third=%.3f/%.3f/%.3f best5_share=%.4f cached_from=%s"
            % (d["id"], d["cand_id"], what, d["public_score"], d["score_se"], m["gross_sharpe"], m["turnover"],
               m["active_fraction"], c["0"], c["1"], c["2"], c["3"], th[0], th[1], th[2],
               g["share_of_net_return_from_best_5_days"], d.get("cached_from")))


def lines(path, prefix):
    out = []
    for ln in open(SEAT + "/" + path):
        if ln.startswith(prefix):
            out.append(ln.rstrip())
    return out


PAT = re.compile(r"(\S+) (\S+) challenger=(\S+) incumbent=(\S+) sharpe_challenger=(\S+) sharpe_incumbent=(\S+) "
                 r"delta=(\S+) se=(\S+) z=(\S+)")


def short(ln):
    return PAT.match(ln).groups()


# ---------------------------------------------------------------- learned tests (no break)
out = []
out.append("Seat A.2, stage r1e2: the learned-slope rule on smoothed z-scores, dev split, no break.")
out.append("Rule: forecast = b1 * z(EMA3 f01) + b3 * z(EMA3 f03); (b1, b3) = pooled OLS slopes of the next-day returns of the")
out.append("last MEMORY days on the two z-scores, computed inside positions(); weights proportional to forecast, gross 1.")
out.append("Evaluations (lines copied from the replies of `swarm eval`, split train):")
for fname, what in (
        ("e0_incumbent.json", "incumbent rank(f03), scored by id"),
        ("r_a1_rank_ema3_f01.json", "seat A.1 rank(EMA3 f01) book, scored by id"),
        ("r_a1_z_ema3_f03.json", "seat A.1 z(EMA3 f03) book, scored by id"),
        ("r_a1_adaptive_m125.json", "seat A.1 adaptive rule (rank books weighted by trailing 125-day return), scored by id"),
        ("e6_z_ema3_f01.json", "c11 fixed z(EMA3 f01)"),
        ("e7a_learned_m125.json", "c12 learned slopes, MEMORY 125"),
        ("e7b_learned_m250.json", "c13 learned slopes, MEMORY 250"),
        ("e9_lag_learned_m250.json", "c14 = c13 with every feature row lagged one more day")):
    out.append("  " + eval_line(fname, what))
out.append("")
out.append("Paired tests (each line is one reply of `swarm stats sharpe_diff_test` on the evaluator's daily net returns;")
out.append("challenger minus incumbent; parts: all = days 0-1499, third1/2/3 = 500 days each, b0250.. = the 250 days from that day):")
for ln in lines("out/paired_tests.txt", "s2_"):
    out.append("  " + ln)
open(SEAT + "/facts/A2_s2_learned_tests.txt", "w", newline=NL).write(NL.join(out) + NL)

# ---------------------------------------------------------------- break tests
out = []
out.append("Seat A.2, stage r1e2: synthetic break in f01 on the dev split (a stress with an artificial break, not a forecast).")
out.append("From day 750 on every asset carries another asset's path of f01 (one fixed permutation of the 40 asset labels")
out.append("without fixed points, per seed; mk_break.py).  The cross-section and the persistence of f01 are kept, its tie to")
out.append("the asset's own next-day return is cut.  Three rules, three seeds, nine evaluations.")
out.append("Windows: w0750_1105 = days 750-1104, the 355 days from the break (the length of a held-out slice);")
out.append("         w1000_1500 = days 1000-1499, after one 250-day memory has passed.")
out.append("")
out.append("Evaluations (lines copied from the replies of `swarm eval`, split train; whole-split numbers mix 750 unbroken days")
out.append("with 750 broken ones and are not the point):")
for seed in (1, 2, 3):
    for c, what in (("c11_z_ema3_f01", "fixed z(EMA3 f01)"), ("c12_learned_ema3_m125", "learned slopes MEMORY 125"),
                    ("c13_learned_ema3_m250", "learned slopes MEMORY 250")):
        out.append("  " + eval_line("e8_%s_break750_s%d.json" % (c, seed), "%s, break at day 750, seed %d" % (what, seed)))
out.append("")
out.append("Check that a break variant is the base rule before the break (daily net returns of the evaluator's series):")
for ln in open(SEAT + "/out/prebreak_equality.txt"):
    out.append("  " + ln.rstrip())
out.append("")
brk = lines("out/paired_tests_s2.txt", "brk_")
sh = {}
for ln in brk:
    label, part, chal, inc, sc, si, delta, se, z = short(ln)
    sh[(label, part)] = (sc, si, delta, se, z)
out.append("Net Sharpe by window (copied from the sharpe_challenger / sharpe_incumbent fields of the lines below):")
for part, wname in (("w0750_1105", "days 750-1104"), ("w1000_1500", "days 1000-1499")):
    ref = sh[("brk_ref_zema3f03_vs_incumbent", part)]
    out.append("  %s: incumbent rank(f03) %s | z(EMA3 f03), no f01 in it %s" % (wname, ref[1], ref[0]))
    for rule, key in (("fixed z(EMA3 f01)", "fixed"), ("learned slopes MEMORY 125", "learned125"),
                      ("learned slopes MEMORY 250", "learned250")):
        vals = [sh[("brk_s%d_%s_vs_incumbent" % (s, key), part)][0] for s in (1, 2, 3)]
        out.append("  %s: %s after the break, seeds 1/2/3: %s / %s / %s" % (wname, rule, vals[0], vals[1], vals[2]))
out.append("")
out.append("Paired differences after the break, seeds 1/2/3 (delta, se, z copied from the lines below):")
for part, wname in (("w0750_1105", "days 750-1104"), ("w1000_1500", "days 1000-1499")):
    for a, b, text in (("learned250", "incumbent", "learned MEMORY 250 minus incumbent"),
                       ("learned250", "zema3f03", "learned MEMORY 250 minus z(EMA3 f03)"),
                       ("learned250", "fixed", "learned MEMORY 250 minus fixed z(EMA3 f01)"),
                       ("learned125", "incumbent", "learned MEMORY 125 minus incumbent"),
                       ("learned125", "zema3f03", "learned MEMORY 125 minus z(EMA3 f03)"),
                       ("learned250", "learned125", "learned MEMORY 250 minus learned MEMORY 125"),
                       ("fixed", "incumbent", "fixed z(EMA3 f01) minus incumbent"),
                       ("fixed", "zema3f03", "fixed z(EMA3 f01) minus z(EMA3 f03)")):
        cells = []
        for s in (1, 2, 3):
            sc, si, delta, se, z = sh[("brk_s%d_%s_vs_%s" % (s, a, b), part)]
            cells.append("%s (se %s, z %s)" % (delta, se, z))
        out.append("  %s, %s: %s" % (wname, text, " | ".join(cells)))
out.append("")
out.append("All lines (one reply of `swarm stats sharpe_diff_test` each; challenger minus incumbent):")
for ln in brk:
    out.append("  " + ln)
open(SEAT + "/facts/A2_s2_break_tests.txt", "w", newline=NL).write(NL.join(out) + NL)
print("wrote facts/A2_s2_learned_tests.txt and facts/A2_s2_break_tests.txt")
