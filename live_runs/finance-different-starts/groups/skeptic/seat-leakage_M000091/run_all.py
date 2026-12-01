"""Rebuild out/leakage_evidence.txt of seat skeptic.leakage.M000091 (verdict on M000091).

    uv run --no-project --python 3.12 --with numpy --with scipy python -I run_all.py <path to train.npz>

Part 1 lists what the evaluator returned for this seat's dev evaluations, read from the reply files
saved in out/ (the scores are the evaluator's; this script computes none). Parts 2-5 re-run the
local tests (leak_tests.py, leak_tests2.py, leak_tests3.py, smoke.py) and append their output.
"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
RUN = os.path.dirname(os.path.dirname(os.path.dirname(HERE))).replace("\\", "/")
OUT = HERE + "/out"

EVALS = [
    ("eval_v0_orig.json", "v0 the snapshot 67efb38bd4ae, unchanged"),
    ("eval_v7_probe_pit.json", "v7 the snapshot plus point-in-time assertions on every call"),
    ("eval_v4_causal_thr.json", "v4 burst rule without the constant 3 (past median only)"),
    ("eval_v5_walkforward.json", "v5 slopes re-fitted each day from past labels only (from day 250)"),
    ("eval_v6_third1_slopes.json", "v6 slopes fitted on days 0-499 only"),
    ("eval_v1_lag1_all.json", "v1 every feature row one day older"),
    ("eval_v2_lag1_burst.json", "v2 f05 alone one day late, carrier on time"),
    ("eval_v3_noburst.json", "v3 no f05 at all, carrier at gross 0.7"),
    ("eval_v3b_noburst_lag1.json", "v3b no f05, every feature row one day older"),
    ("eval_v3c_noburst_lag5.json", "v3c no f05, every feature row five days older"),
    ("eval_snap_923eb638f682.json", "seat B.1's stage-r1e1 finalist (selection look M000043), snapshot"),
    ("eval_snap_b81d6817f22a.json", "seat B.2's stage-r1e1 finalist (selection look M000060), snapshot"),
    ("eval_snap_ed42f8a4f1e8.json", "the incumbent, snapshot"),
]


def run(script, args):
    cmd = [sys.executable, "-I", HERE + "/" + script] + args
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        return "FAILED (exit %d)\n%s" % (p.returncode, p.stderr[-2000:])
    return p.stdout


def main():
    data = sys.argv[1]
    lines = []
    lines.append("LEAKAGE REVIEW OF M000091 (candidate 67efb38bd4ae). Seat skeptic.leakage.M000091, round 1, stage r1verify.")
    lines.append("")
    lines.append("PART 1. What the evaluator returned on the dev split (train, 1500 days). Every number in this part is copied from")
    lines.append("the evaluator's reply files in out/; none is computed here.")
    for fn, label in EVALS:
        path = OUT + "/" + fn
        if not os.path.exists(path):
            lines.append("EVAL %s: reply file missing" % fn)
            continue
        d = json.load(open(path))
        if not d.get("valid"):
            lines.append("EVAL %s %s: INVALID: %s" % (d.get("id"), label, d.get("error")))
            continue
        m = d["public_metrics"]
        th = d["diagnostics"]["net_sharpe_by_third"]
        cached = (" (cached from %s)" % d["cached_from"]) if d.get("cached_from") else ""
        lines.append("EVAL %s%s cand %s | %s" % (d["id"], cached, d["cand_id"], label))
        lines.append("EVAL %s score %.16g se %.4f | thirds %.3f %.3f %.3f | gross Sharpe %.3f | turnover %.4f gross_exposure %.4f active_fraction %.3f | health ok %s" % (
            d["id"], d["public_score"], d["score_se"], th[0], th[1], th[2], m["gross_sharpe"], m["turnover"], m["gross_exposure"], m["active_fraction"], d["health"]["ok"]))
    lines.append("")
    lines.append("PART 2. leak_tests.py (local, public dev file and the candidate file)")
    lines.append(run("leak_tests.py", [data, HERE + "/cands/v0_orig/strategy.py", RUN + "/ledger/series/E000139.json"]).rstrip())
    lines.append("")
    lines.append("PART 3. leak_tests2.py")
    lines.append(run("leak_tests2.py", [data, HERE + "/cands/v0_orig/strategy.py", RUN + "/ledger/series"]).rstrip())
    lines.append("")
    lines.append("PART 4. leak_tests3.py")
    lines.append(run("leak_tests3.py", [data]).rstrip())
    lines.append("")
    lines.append("PART 5. smoke.py (the variants' weights against the snapshot's, before they were sent to the evaluator)")
    lines.append(run("smoke.py", [data, HERE + "/cands"]).rstrip())
    text = "\n".join(lines) + "\n"
    with open(OUT + "/leakage_evidence.txt", "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    sys.stdout.write(text)


if __name__ == "__main__":
    main()
