"""Print the read-outs of the three-arm test from readouts.json (written by score_pool.py) as plain tables.

    python -B print_readouts.py [readouts.json]
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ARMS = {"F": "far field", "H": "home field", "N": "no assignment"}
SHARES = {
    "agent-01": "clinical-trial borrowing", "agent-04": "livestock genetic evaluation",
    "agent-07": "weather forecast verification", "agent-10": "health-record missingness",
    "agent-02": "deal terms, sponsor record", "agent-05": "co-investment selection, conduct",
    "agent-08": "credit-risk practice", "agent-11": "published predictors vs average",
}


def f(x, digits=4, plus=True):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "-"
    return f"{x:+.{digits}f}" if plus else f"{x:.{digits}f}"


def main(argv: list[str]) -> int:
    path = Path(argv[1]) if len(argv) > 1 else Path(__file__).resolve().parent / "readouts.json"
    r = json.loads(path.read_text(encoding="utf-8"))
    agents = r["agents"]
    shipped = r.get("shipped", {})
    print(f"fresh worlds: {r.get('worlds')}   (seed {r.get('seed')} onward)")
    for note in r.get("notes", []):
        print("NOTE:", note)

    print("\n== 1. each agent ==")
    print(f"{'agent':<9}{'arm':<4}{'charged with':<34}{'dev runs':>8}{'sel looks':>10}{'cands':>6}  {'dev':>8} {'selection':>9} {'held-out gain (z)':>19}  {'true gain':>9} {'of good':>8} {'of oracle':>9} {'fail':>5}")
    for name, a in agents.items():
        s = shipped.get(name, {})
        ho = s.get("held_out_gain") or {}
        tg = (r.get("true_gain") or {}).get(name, {})
        print(f"{name:<9}{a['arm']:<4}{SHARES.get(name, '(nothing)'):<34}{a['dev_evaluations']:>8}{a['selection_looks']:>10}{a['distinct_candidates']:>6}  "
              f"{f(s.get('train'), 4, False):>8} {f(s.get('selection'), 4, False):>9} "
              f"{(f(ho.get('gain')) + ' (' + f(ho.get('z'), 1, False) + ')') if ho else '-':>19}  "
              f"{f(a.get('true_gain')):>9} {f(a.get('share_of_good'), 2, False):>8} {f(a.get('share_of_oracle'), 2, False):>9} {tg.get('failed_evaluations', '-'):>5}"
              + ("" if a.get("finalist") else "   NO FINALIST")
              + ("" if s.get("matches_the_run", True) else "   (selection score differs from the run's)")
              + ("" if s.get("healthy", True) else "   UNHEALTHY"))
    for ref in ("good.py", "oracle", "oracle without sponsor effects"):
        tg = (r.get("true_gain") or {}).get(ref)
        s = shipped.get(ref, {})
        ho = s.get("held_out_gain") or {}
        if tg:
            print(f"{ref:<47}{'':>24}  {f(s.get('train'), 4, False):>8} {f(s.get('selection'), 4, False):>9} "
                  f"{(f(ho.get('gain')) + ' (' + f(ho.get('z'), 1, False) + ')') if ho else '-':>19}  {f(tg['mean']):>9}   se {f(tg['se'], 4, False)}")
    if "seconds_per_evaluation" in r:
        slow = {k: round(v, 1) for k, v in r["seconds_per_evaluation"].items() if v >= 1.0}
        print("seconds per evaluation (median, only those of a second or more):", slow or "none")

    if "arms" not in r:
        return 0
    print("\n== 2. arms: true gain over the incumbent, per finalist ==")
    for arm, a in r["arms"].items():
        gains = "  ".join(f(g) for g in a["gains"])
        print(f"{arm} {ARMS[arm]:<14} {gains}    mean {f(a['mean'])}   min {f(min(a['gains']))}   max {f(max(a['gains']))}")
    for pair, t in r["arm_tests"].items():
        print(f"   {pair}: difference of means {f(t['difference'])}, exact two-sided p {t['p_two_sided']:.3f} ({t['arrangements']} arrangements), "
              f"{'SEPARATED' if t['separated'] else 'not separated'}")

    print("\n== 3. what merging would give (true gain; mean over worlds, se over worlds) ==")
    print(f"{'':<18}{'mean of four':>13}{'best of four by selection':>28}{'best in hindsight':>19}{'blend of four':>16}")
    for arm, a in r["arms"].items():
        b, h, bl = a["best_of_four_by_selection"], a["best_of_four_in_hindsight"], a["blend"] or {}
        print(f"{arm} {ARMS[arm]:<15}{f(a['mean']):>13}{(f(b['mean']) + ' (' + f(b['se'], 4, False) + ')'):>28}{f(h['mean']):>19}{(f(bl.get('mean')) + ' (' + f(bl.get('se'), 4, False) + ')'):>16}")
    t = r["all_twelve"]
    print(f"{'all twelve':<18}{'':>13}{(f(t['best_by_selection']['mean']) + ' (' + f(t['best_by_selection']['se'], 4, False) + ')'):>28}{f(t['best_in_hindsight']['mean']):>19}"
          f"{(f((t['blend'] or {}).get('mean')) + ' (' + f((t['blend'] or {}).get('se'), 4, False) + ')'):>16}")
    for pair, d in r["merged_differences"].items():
        b, bl = d.get("best_of_four_by_selection") or {}, d.get("blend") or {}
        print(f"   {pair}: best of four {f(b.get('mean'))} (se {f(b.get('se'), 4, False)}), blend {f(bl.get('mean'))} (se {f(bl.get('se'), 4, False)})")

    print("\n== 4. apartness ==")
    al = r["alikeness_dev"]
    print("kit's alikeness on dev (residual correlation; 0.8 and above counts as one line):")
    print("   mean within arm:", {k: (None if v is None else round(v, 3)) for k, v in al["summary"]["within"].items()},
          " lowest within arm:", {k: (None if v is None else round(v, 3)) for k, v in al["summary"]["within_min"].items()},
          " mean between arms:", None if al["summary"]["between"] is None else round(al["summary"]["between"], 3))
    print("   lines among all twelve:", al["lines_all"])
    print("   lines by arm:", al["lines_by_arm"])
    lc = r["logodds_correlation"]
    print("correlation of predicted log-odds on fresh slices:")
    print("   mean within arm:", {k: (None if v is None else round(v, 3)) for k, v in lc["summary"]["within"].items()},
          " lowest within arm:", {k: (None if v is None else round(v, 3)) for k, v in lc["summary"]["within_min"].items()},
          " mean between arms:", None if lc["summary"]["between"] is None else round(lc["summary"]["between"], 3))
    print("spread verdict on the last confirmation slice of each fresh world (share of worlds):")
    for arm, a in r["arms"].items():
        v = a["spread_verdicts_confirm_3"]
        n = max(1, sum(v.values()))
        print(f"   {arm} {ARMS[arm]:<14}", {k: round(c / n, 2) for k, c in v.items() if c})
    v = r["all_twelve"]["spread_verdicts_confirm_3"]
    n = max(1, sum(v.values()))
    print(f"   {'all twelve':<16}", {k: round(c / n, 2) for k, c in v.items() if c})

    print("\n== 5. what each finalist's log-odds carry (coefficient per unit; planted value first) ==")
    c = r["carried"]
    names = [n for n in c["by_candidate"] if c["by_candidate"][n]]
    short = [n.replace("agent-", "a") for n in names]
    print(f"{'term':<44}{'planted':>8}" + "".join(f"{s[:7]:>8}" for s in short))
    for i, term in enumerate(c["terms"]):
        print(f"{term:<44}{c['planted'][i]:>+8.2f}" + "".join(f"{c['by_candidate'][n]['coefficients'][i]:>+8.2f}" for n in names))
    print(f"{'R2 of this description':<44}{'':>8}" + "".join(f"{c['by_candidate'][n]['r2']:>8.2f}" for n in names))
    print(f"{'sd of predicted log-odds':<44}{'':>8}" + "".join(f"{c['by_candidate'][n]['sd_logodds']:>8.2f}" for n in names))
    missing = [n for n in c["by_candidate"] if not c["by_candidate"][n]]
    if missing:
        print("not described (a probability was not finite on some fresh slice):", missing)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
