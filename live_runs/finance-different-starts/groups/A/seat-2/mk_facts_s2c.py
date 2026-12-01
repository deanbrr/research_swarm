"""Assemble facts/A2_s2_shape_controls.txt (seat A.2, stage r1e2): the shape controls on the smoothed f03 book.

Parts 1 and 2 are copied from saved tool outputs (evals/*.json, lines "s2c_" of out/paired_tests.txt) and
never recomputed.  Part 3 is an observation about the public dev data (no score): the mean next-day return
by bin of the within-day z-score of the smoothed feature.
"""

import json
import sys

import numpy as np

SEAT = ("C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/"
        "e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-fin-starts-1/groups/A/seat-2")
sys.path.insert(0, SEAT)
import replica as rp  # noqa: E402
import s2lib as L     # noqa: E402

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


out = []
out.append("Seat A.2, stage r1e2: shape controls on the smoothed f03 book (causal EMA of f03, half-life 3 days, no f01).")
out.append("")
out.append("1. Evaluations (lines copied from the replies of `swarm eval`, split train):")
for fname, what in (("e0_incumbent.json", "incumbent rank(f03), scored by id"),
                    ("r_a1_rank_ema3_f03.json", "seat A.1 rank(EMA3 f03) book, scored by id"),
                    ("e10a_nscore_ema3_f03.json", "c15 normal scores of the ranks of EMA3 f03"),
                    ("r_a1_z_ema3_f03.json", "seat A.1 z(EMA3 f03) book, scored by id"),
                    ("e10b_zpow15_ema3_f03.json", "c16 sign(z) * |z| ** 1.5 on EMA3 f03 (exponent picked on dev)")):
    out.append("  " + eval_line(fname, what))
out.append("")
out.append("2. Paired tests (each line one reply of `swarm stats sharpe_diff_test` on the evaluator's daily net returns;")
out.append("challenger minus incumbent):")
for ln in open(SEAT + "/out/paired_tests.txt"):
    if ln.startswith("s2c_"):
        out.append("  " + ln.rstrip())
out.append("")
out.append("3. The relation itself on the public dev data (an observation, not a score): mean next-day return, with the")
out.append("day's cross-sectional mean removed, by bin of the within-day z-score of the smoothed feature; se = sd of the")
out.append("bin's demeaned returns / sqrt(n), cells treated as independent; slope = mean return / mean z of the bin.")
F, R = rp.load()
Rd = R - R.mean(axis=1, keepdims=True)
edges = [-9, -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 9]
for k, tag in ((3, "f03"), (1, "f01")):
    z = L.zscore(L.ema(F[:, :, k]))
    out.append("  EMA3 %s: largest |z| in the 60000 dev cells %.3f; cells with |z| > 3: %d" % (tag, np.abs(z).max(),
                                                                                               int((np.abs(z) > 3).sum())))
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (z >= lo) & (z < hi)
        r = Rd[m] * 1e4
        out.append("  EMA3 %s bin z in [%+.1f, %+.1f): n=%5d mean z=%+.2f mean return=%+6.2f bp (se %.2f) slope=%+6.2f bp per unit z"
                   % (tag, lo, hi, int(m.sum()), z[m].mean(), r.mean(), r.std(ddof=1) / np.sqrt(m.sum()), r.mean() / z[m].mean()))
    inner = np.abs(z) < 1.0
    outer = ~inner
    for name, m in (("|z| < 1", inner), ("|z| >= 1", outer)):
        b = (z[m] * Rd[m]).sum() / (z[m] ** 2).sum() * 1e4
        resid = Rd[m] * 1e4 - b * z[m]
        se = resid.std(ddof=1) / np.sqrt((z[m] ** 2).sum())
        out.append("  EMA3 %s least-squares slope through zero on cells with %s: %+.2f bp per unit z (se %.2f, n=%d)"
                   % (tag, name, b, se, int(m.sum())))
open(SEAT + "/facts/A2_s2_shape_controls.txt", "w", newline=NL).write(NL.join(out) + NL)
print(NL.join(out))
