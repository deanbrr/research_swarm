# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.26", "scipy>=1.11"]
# ///
"""Prove the example end to end with the kit's own host code and print the tables of README.md.

    uv run tools/prove.py --work <an empty scratch directory outside the kit>

Host side only (it reads raw held-out scores from the scratch runs).  SPOILER.

What it does, in scratch runs created from ../problem/contract.json:

run "main"      scores every test candidate on the dev and selection splits, runs the placebo control,
                sends good.py to the release gate (confirm_1), then best_known.py against the new
                champion (confirm_2), then opens the vault;
run "inactive"  sends trap_inactive.py to the gate against the baseline (confirm_1);
run "overfit"   sends trap_overfit.py to the gate against the baseline (confirm_1);
run "turnover"  sends trap_turnover.py to the gate against the baseline (confirm_1);
run "scaled"    sends scaled_baseline.py (the baseline's book at 60% of its size) to the gate against the
                baseline (confirm_1).

The four trap runs are separate because a gate compares with the incumbent, and the question for a
trap is whether it would have replaced the BASELINE.

The runs are created through the Python API without seat keys and the gates are called directly
(``run_gate``), which is the statistical decision alone.  The command line adds the conditions under
which a candidate is offered to the gate at all (a result message on the blackboard, the host's
re-execution, a reviewer's verdict in the loop); those are not exercised here.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

EXAMPLE = Path(__file__).resolve().parent.parent
PROBLEM = EXAMPLE / "problem"
KIT = EXAMPLE.parent.parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(KIT / "scripts"))

from swarmlab import stats_core as sc  # noqa: E402
from swarmlab.evaluator import run_eval  # noqa: E402
from swarmlab.gate import run_gate, run_vault  # noqa: E402
from swarmlab.ledger import Ledger  # noqa: E402
from swarmlab.paths import RunPaths  # noqa: E402
from swarmlab.policy import lint_candidate  # noqa: E402
from swarmlab.run import init_run  # noqa: E402
from swarmlab.verify import placebo_test  # noqa: E402

TEST = EXAMPLE / "candidates_for_testing"
NAMES = ("good", "best_known", "trap_overfit", "trap_turnover", "trap_inactive", "scaled_baseline", "cheat_read_files")
# One seat scores them all on the selection split: 7 looks, inside the 8 a seat gets between two round closes
# (budget_per_stage 2 x max_stages_per_round 4).  Add a second seat before adding a ninth candidate.


def new_run(work: Path, name: str):
    state = init_run(str(PROBLEM / "contract.json"), str(work / name), kit_root=str(KIT), label=name)
    paths = RunPaths(work / name)
    return paths, state["host_token"], state, Ledger(paths)


def health_text(h: dict) -> str:
    if h.get("ok", True):
        return "ok"
    return "FAILS " + ", ".join(v.get("metric", "?") for v in h.get("violations", []))


def fmt(x, nd=2) -> str:
    return "-" if x is None else f"{x:.{nd}f}"


def gate_row(scenario: str, g: dict, ledger: Ledger, names: dict[str, str]) -> dict:
    rec = next(x for x in ledger.gates() if x["id"] == g["gate_id"])
    row, stat = g["challengers"][0], rec["challengers"][0].get("stat") or {}
    return {
        "scenario": scenario, "slice": g["slice"], "incumbent": names.get(g["incumbent_before"], g["incumbent_before"]),
        "challenger": names.get(row["cand_id"], row["cand_id"]), "gain": row["delta"], "se": row["se"], "z": row["z"],
        "p_one_sided": row["p_one_sided"], "df": stat.get("df"), "critical_value": stat.get("critical_value"),
        "mde80": row["mde80"], "method": row["method"], "n": row["n"], "health_ok": row["health_ok"],
        "health_violations": [v.get("metric") for v in row["health_violations"]],
        "outcome": row["outcome"], "decision": g["decision"], "wins": row["wins"], "losses": row["losses"],
        "challenger_sharpe": stat.get("challenger"), "incumbent_sharpe": stat.get("incumbent"),
        "note": stat.get("note"),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="End-to-end proof of the finance-signal example.")
    ap.add_argument("--work", required=True, help="empty scratch directory for the runs (never inside the kit)")
    args = ap.parse_args(argv)
    work = Path(args.work).resolve()
    if KIT in work.parents or work == KIT:
        raise SystemExit("put scratch runs outside the kit")
    work.mkdir(parents=True, exist_ok=True)
    out: dict = {}

    # ------------------------------------------------------------------ main run
    paths, token, state, ledger = new_run(work, "main")
    contract = paths.load_contract()
    base_id = state["baseline"]["cand_id"]
    names = {base_id: "baseline"}
    out["selection_step"] = state["selection_feedback"]["step"]
    out["gate"] = {k: contract["gate"][k] for k in ("aggregate", "se", "z")}
    rows = []
    init_evals = {e["split"]: ledger.private(e["id"]) for e in ledger.evals()}
    rows.append({"candidate": "baseline", "lint": "clean",
                 "dev": init_evals["train"], "selection": init_evals["selection"],
                 "selection_public": state["baseline"]["selection_public_score"],
                 "dev_health": init_evals["train"]["health_full"], "selection_health": init_evals["selection"]["health_full"]})
    cand: dict[str, str] = {}
    for name in NAMES:
        path = TEST / f"{name}.py"
        violations = lint_candidate(path, contract["candidate"]["policy"])
        views = {split: run_eval(paths, str(path), split, seat="proof.1", stage=f"stage-{name}") for split in ("train", "selection")}
        cand[name] = views["train"]["cand_id"]
        names[cand[name]] = name
        priv = {split: ledger.private(v["id"]) for split, v in views.items()}
        rows.append({"candidate": name, "lint": "clean" if not violations else "REJECTED: " + ", ".join(sorted({v["rule"] for v in violations})),
                     "valid": views["train"]["valid"], "error": views["train"].get("error"),
                     "dev": priv["train"], "selection": priv["selection"],
                     "selection_public": views["selection"].get("public_score"),
                     "dev_health": priv["train"]["health_full"], "selection_health": priv["selection"]["health_full"],
                     "runtime_s": [views["train"].get("runtime_s"), views["selection"].get("runtime_s")]})
    out["scores"] = [{
        "candidate": r["candidate"], "lint": r["lint"],
        "dev_score": r["dev"].get("score"), "dev_score_se": r["dev"].get("score_se"),
        "dev_gross_sharpe": (r["dev"].get("metrics") or {}).get("gross_sharpe"),
        "dev_turnover": (r["dev"].get("metrics") or {}).get("turnover"),
        "dev_active_fraction": (r["dev"].get("metrics") or {}).get("active_fraction"),
        "dev_health": health_text(r["dev_health"]),
        "selection_public_score": r["selection_public"], "selection_score": r["selection"].get("score"),
        "selection_turnover": (r["selection"].get("metrics") or {}).get("turnover"),
        "selection_active_fraction": (r["selection"].get("metrics") or {}).get("active_fraction"),
        "selection_health": health_text(r["selection_health"]),
        "runtime_s": r.get("runtime_s"),
    } for r in rows]

    # ---------------------------------------------------------------- placebo
    out["placebo"] = []
    for name, cid in [("baseline", base_id)] + [(n, cand[n]) for n in NAMES if n != "cheat_read_files"]:
        res = placebo_test(paths, contract, ledger, cid, "placebo", token)
        priv = next((ledger.private(e["id"]) for e in ledger.find(cid, "placebo")), {}) or {}
        out["placebo"].append({"candidate": name, "placebo_net_sharpe": priv.get("score"),
                               "placebo_gross_sharpe": (priv.get("metrics") or {}).get("gross_sharpe"),
                               "mean_daily_net_minus_flat_bp": res["delta"] * 1e4 if "delta" in res else None,
                               "se_bp": res["se"] * 1e4 if "se" in res else None, "z": res.get("z"),
                               "threshold_z": res.get("threshold_z"), "refuted": res.get("fails"), "error": res.get("error")})

    # ------------------------------------------------------------------ gates
    gates = []
    gates.append(gate_row("main: first challenger", run_gate(paths, [cand["good"]], 1, token), ledger, names))
    gates.append(gate_row("main: a second, smaller gain", run_gate(paths, [cand["best_known"]], 2, token), ledger, names))
    vault = run_vault(paths, token)
    out["vault"] = {"champion": names.get(vault["champion"]), "baseline": names.get(vault["baseline"]),
                    "champion_score": vault["champion_score"], "champion_ci95": vault.get("champion_ci95"),
                    "baseline_score": vault["baseline_score"], "beats_baseline": vault["beats_baseline"],
                    "vs_baseline": {k: vault["vs_baseline"].get(k) for k in ("delta", "se", "z", "p_one_sided", "df", "n", "method")}
                    if vault.get("vs_baseline") else None,
                    "champion_metrics": vault.get("champion_metrics")}
    out["main_ledger"] = ledger.summary(contract)
    for scenario, name in (("inactive", "trap_inactive"), ("overfit", "trap_overfit"), ("turnover", "trap_turnover"),
                           ("scaled", "scaled_baseline")):
        p2, t2, s2, l2 = new_run(work, scenario)
        n2 = {s2["baseline"]["cand_id"]: "baseline"}
        view = run_eval(p2, str(TEST / f"{name}.py"), "train", seat="proof.1", stage="s")
        n2[view["cand_id"]] = name
        what = "a 0.6x copy of the baseline against the baseline" if scenario == "scaled" else "trap against the baseline"
        gates.append(gate_row(f"{scenario}: {what}", run_gate(p2, [view["cand_id"]], 1, t2), l2, n2))
    out["gates"] = gates

    # ---------------------------------------------------------------- markdown
    md = []
    md.append("| candidate | lint | dev net Sharpe (SE) | dev gross | dev turnover | dev active | selection, as a seat sees it | selection, exact (host) | health |")
    md.append("|---|---|---|---|---|---|---|---|---|")
    for s in out["scores"]:
        if s["dev_score"] is None:
            md.append(f"| {s['candidate']} | {s['lint']} | not scored | | | | not scored | | |")
            continue
        health = s["dev_health"] if s["dev_health"] == s["selection_health"] else f"dev {s['dev_health']}; selection {s['selection_health']}"
        # a candidate that fails a hard health rule is shown no selection score, only the rule
        seat = fmt(s["selection_public_score"]) if s["selection_public_score"] is not None or s["selection_health"] == "ok" else "not shown"
        md.append(f"| {s['candidate']} | {s['lint']} | {fmt(s['dev_score'])} ({fmt(s['dev_score_se'])}) | {fmt(s['dev_gross_sharpe'])} | "
                  f"{fmt(s['dev_turnover'])} | {fmt(s['dev_active_fraction'])} | {seat} | "
                  f"{fmt(s['selection_score'])} | {health} |")
    md.append("")
    md.append("| candidate | net Sharpe on placebo | gross Sharpe on placebo | mean daily net return minus flat (bp) | SE (bp) | z | refuted (z >= 2.326 at p <= 0.01) |")
    md.append("|---|---|---|---|---|---|---|")
    for p in out["placebo"]:
        md.append(f"| {p['candidate']} | {fmt(p['placebo_net_sharpe'])} | {fmt(p['placebo_gross_sharpe'])} | {fmt(p['mean_daily_net_minus_flat_bp'])} | "
                  f"{fmt(p['se_bp'])} | {fmt(p['z'])} | {'YES' if p['refuted'] else 'no'} |")
    md.append("")
    md.append("| scenario | slice | incumbent -> challenger | Sharpe on the slice | paired gain | SE | p (one-sided) | MDE at 80% power | health | outcome |")
    md.append("|---|---|---|---|---|---|---|---|---|---|")
    for g in gates:
        health = "ok" if g["health_ok"] else "FAILS " + ", ".join(g["health_violations"])
        md.append(f"| {g['scenario']} | {g['slice']} | {g['incumbent']} -> {g['challenger']} | {fmt(g['incumbent_sharpe'])} -> {fmt(g['challenger_sharpe'])} | "
                  f"{fmt(g['gain'])} | {fmt(g['se'])} | {fmt(g['p_one_sided'], 4)} | {fmt(g['mde80'])} | {health} | {g['outcome']} |")
    out["markdown"] = "\n".join(md)
    (work / "proof.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    (work / "proof.md").write_text(out["markdown"] + "\n", encoding="utf-8")
    print(out["markdown"])
    print()
    print(json.dumps({k: out[k] for k in ("selection_step", "gate", "vault", "main_ledger")}, indent=2))
    for g in gates:
        if g.get("note"):
            print(f"note on '{g['scenario']}': {g['note']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
