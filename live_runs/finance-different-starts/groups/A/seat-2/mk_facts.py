"""Freeze the evidence tables of seat A.2, round 1 stage 1, into text artifacts under facts/.

Every number is copied from an evaluator reply (evals/*.json, saved output of `swarm eval`) or from a
line of out/paired_tests.txt (saved output of `swarm stats sharpe_diff_test` on the evaluator's daily
series, produced by paired.sh).  The only arithmetic done here is the difference of two evaluator
numbers and the ratio cost / volatility, both labelled as such.

Regenerate:  uv run --no-project --python 3.12 python groups/A/seat-2/mk_facts.py        (the three stage tables)
             uv run --no-project --python 3.12 python groups/A/seat-2/mk_facts.py f03    (A2_shape_on_f03.txt only)
"""

import json
import math
import os
import sys

SEAT = ("C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/"
        "e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-fin-starts-1/groups/A/seat-2")

EVALS = [
    ("e0_incumbent", "incumbent", "rank(f03), the incumbent ed42f8a4f1e8"),
    ("e1_control", "control", "rank(f01): the incumbent's file with f01 for f03 (c1_control_rank_f01.py)"),
    ("e2a_z", "z", "within-day z-score of f01 (c2_z_f01.py)"),
    ("e2b_zvol", "zvol", "z-score of f01 / trailing volatility (c3_z_f01_over_vol.py)"),
    ("e3a_two_expanding", "two_expanding", "z(f01)+a*z(f03), a learned on all past days (c4_two_signal_expanding.py)"),
    ("e3b_two_250d", "two_250d", "z(f01)+a*z(f03), a learned on the last 250 days (c5_two_signal_250d.py)"),
    ("e4a_lag_z", "lagged_z", "c2 with every feature row lagged one more day (c6_lag_z_f01.py)"),
    ("e4b_lag_two_expanding", "lagged_two_expanding", "c4 with every feature row lagged one more day (c7_lag_two_signal_expanding.py)"),
    ("e5_z_f03", "z_f03", "within-day z-score of f03: the incumbent with z-score weights (c9_z_f03.py)"),
]


def load_evals():
    out = {}
    for fname, key, desc in EVALS:
        path = SEAT + "/evals/" + fname + ".json"
        if not os.path.exists(path):
            continue
        with open(path) as fh:
            d = json.load(fh)
        d["_desc"] = desc
        out[key] = d
    return out


def eval_line(key, d):
    m, g = d["public_metrics"], d["diagnostics"]
    cm = g["net_sharpe_at_cost_multiple"]
    th = g["net_sharpe_by_third"]
    daily_vol_bp = m["annual_volatility"] / math.sqrt(252.0) * 1e4
    return ("%s %s: net_sharpe=%.4f score_se=%.4f gross_sharpe=%.4f turnover=%.4f active_fraction=%.4f "
            "net_at_0x=%.4f net_at_1x=%.4f net_at_2x=%.4f net_at_3x=%.4f thirds=%.3f/%.3f/%.3f "
            "gross_bp=%.3f cost_bp=%.3f annual_vol=%.5f cost_over_daily_vol=%.4f best5_share=%.4f"
            % (d["id"], key, d["public_score"], d["score_se"], m["gross_sharpe"], m["turnover"],
               m["active_fraction"], cm["0"], cm["1"], cm["2"], cm["3"], th[0], th[1], th[2],
               g["mean_daily_gross_bp"], g["mean_daily_cost_bp"], m["annual_volatility"],
               g["mean_daily_cost_bp"] / daily_vol_bp, g["share_of_net_return_from_best_5_days"]))


def diff_line(ev, a, b):
    ca = ev[a]["diagnostics"]["net_sharpe_at_cost_multiple"]
    cb = ev[b]["diagnostics"]["net_sharpe_at_cost_multiple"]
    ta, tb = ev[a]["public_metrics"]["turnover"], ev[b]["public_metrics"]["turnover"]
    return ("%s minus %s (%s minus %s), evaluator net Sharpe by cost multiple: 0x %+.4f | 1x %+.4f | 2x %+.4f | "
            "3x %+.4f ; turnover %.4f against %.4f"
            % (a, b, ev[a]["id"], ev[b]["id"], ca["0"] - cb["0"], ca["1"] - cb["1"], ca["2"] - cb["2"],
               ca["3"] - cb["3"], ta, tb))


def paired(prefixes):
    with open(SEAT + "/out/paired_tests.txt") as fh:
        lines = [ln.rstrip("\n") for ln in fh if ln.strip()]
    return [ln for ln in lines if any(ln.startswith(p + " ") for p in prefixes)]


def write(name, title, keys, diffs, prefixes, notes):
    ev = load_evals()
    out = [title, "=" * len(title), ""]
    out += notes + [""]
    out.append("-- evaluator replies on the dev split (train, days 0-1499), one line per evaluation --")
    for k in keys:
        out.append("   candidate %s = %s" % (k, ev[k]["_desc"]))
    for k in keys:
        out.append(eval_line(k, ev[k]))
    out.append("")
    out.append("-- differences of the evaluator's net Sharpe at 0, 1, 2 and 3 times the cost rate --")
    for a, b in diffs:
        out.append(diff_line(ev, a, b))
    out.append("")
    out.append("-- paired tests: swarm stats sharpe_diff_test on the evaluator's daily net series (annualised) --")
    out.append("   part: all = days 0-1499; third1..3 = days 0-499, 500-999, 1000-1499; bNNNN = the 250 days from day NNNN")
    out += paired(prefixes)
    os.makedirs(SEAT + "/facts", exist_ok=True)
    with open(SEAT + "/facts/" + name, "w", newline="\n") as fh:
        fh.write("\n".join(out) + "\n")
    print("wrote facts/" + name, "(%d lines)" % len(out))


NOTE = ["Seat A.2, round 1, stage r1e1.  No smoothing in time in any book here; gross exposure 1 every day.",
        "Numbers are copied from `swarm eval` replies and `swarm stats sharpe_diff_test` replies; see mk_facts.py."]

MODE = sys.argv[1] if len(sys.argv) > 1 else "stage"
if MODE == "stage":
    write("A2_shape_tests.txt", "Shape of an unsmoothed f01 book: rank, z-score, z-score over volatility",
          ["incumbent", "control", "z", "zvol"],
          [("control", "incumbent"), ("z", "control"), ("zvol", "z"), ("zvol", "control")],
          ["control_vs_incumbent", "z_vs_control", "zvol_vs_z", "zvol_vs_control", "z_vs_incumbent", "zvol_vs_incumbent"],
          NOTE)
    write("A2_two_signal_tests.txt", "f03 beside f01 with a weight learned inside positions() from past rows only",
          ["z", "two_expanding", "two_250d", "control"],
          [("two_expanding", "z"), ("two_250d", "z"), ("two_expanding", "two_250d"), ("two_expanding", "control")],
          ["two_expanding_vs_z", "two_250d_vs_z", "two_expanding_vs_250d", "two_expanding_vs_control"],
          NOTE + ["Both two-signal books hold the z(f01) book for the first 250 days (warm-up), so days 0-249 are identical to z."])
    write("A2_lag_tests.txt", "Red-team: the same rules with every feature row lagged one more day",
          ["z", "lagged_z", "two_expanding", "lagged_two_expanding"],
          [("lagged_z", "z"), ("lagged_two_expanding", "two_expanding")],
          ["z_vs_lagged_z", "two_expanding_vs_lagged"],
          NOTE + ["The lagged variant drops today's feature row and pairs feature row s with returns_hist row s+1 (mk_lag.py).",
                  "It holds nothing on day 0 (active_fraction 0.9993)."])
if MODE == "f03":
    write("A2_shape_on_f03.txt", "Replication of the shape effect on the incumbent's own feature f03: rank against z-score",
          ["incumbent", "z_f03", "control", "z"],
          [("z_f03", "incumbent"), ("z", "control")],
          ["zf03_vs_incumbent", "z_vs_control"],
          NOTE + ["z_f03 is c2_z_f01.py with FEATURE = 3: it contains no f01.  The f01 pair (z against control) is repeated for comparison."])
