"""Seat A.1, stage r1e2: table of the evaluator's replies for shape x smoothing, and the paired tests on its series.

  uv run --no-project --python 3.12 python mk_table_s2.py > out/s2_shape_table.txt

Nothing is recomputed: every number in the first block is copied (rounded) from a saved `swarm eval` reply
(groups/A/seat-1/evals/), and the paired lines are the lines `swarm stats sharpe_diff_test` produced on the
ledger's daily series of this seat's own evaluations (written by paired2.sh).
"""

import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent

ROWS = [
    ("f03", [
        ("e0_incumbent.json", "rank, raw (the incumbent)"),
        ("s2_z_f03_raw.json", "linear (z-score), raw"),
        ("e4_ema_f03_h2.json", "rank on EMA, half-life 2 days"),
        ("e4_ema_f03_h3.json", "rank on EMA, half-life 3 days"),
        ("e4_ema_f03_h4.json", "rank on EMA, half-life 4 days"),
        ("s2_zema_f03_h2.json", "linear on EMA, half-life 2 days"),
        ("s2_zema_f03_h3.json", "linear on EMA, half-life 3 days"),
        ("s2_zema_f03_h4.json", "linear on EMA, half-life 4 days"),
        ("s2_zema_f03_h3_lag1.json", "linear on EMA, half-life 3 days, every feature row one day older"),
    ]),
    ("f01", [
        ("e1_control_f01.json", "rank, raw (control)"),
        ("s2_z_f01_raw.json", "linear (z-score), raw"),
        ("e2_ema_h3.json", "rank on EMA, half-life 3 days"),
        ("s2_zema_f01_h3.json", "linear on EMA, half-life 3 days"),
    ]),
]

PAIRED = ["paired_tests_s2.txt", "paired_tests_s2_plateau.txt", "paired_tests_s2_lag.txt", "paired_tests_s2_f01.txt"]


def main():
    print("Seat A.1, round 1, stage r1e2. Dev split (days 0-1499), cost 10 bp per unit of turnover, gross 1 every day.")
    print("Shape (weights linear in rank, or linear in the value = within-day z-score) x smoothing (causal per-asset EMA")
    print("of the feature before the cross-section is taken). One feature per book; nothing estimated.")
    print("Every number in the first block is copied from a `swarm eval` reply (files in groups/A/seat-1/evals/).")
    for feat, rows in ROWS:
        print()
        print(f"--- books on {feat} ---")
        for fname, label in rows:
            r = json.loads((HERE / "evals" / fname).read_text())
            d, m = r["diagnostics"], r["public_metrics"]
            c = d["net_sharpe_at_cost_multiple"]
            th = d["net_sharpe_by_third"]
            corr = r.get("champion_correlation", {}).get("correlation")
            print(f"{r['id']} {feat} {label}:")
            print(f"  {r['id']} net_sharpe={d['net_sharpe']:.4f} score_se={r['score_se']:.4f} gross_sharpe={d['gross_sharpe']:.4f} "
                  f"turnover={m['turnover']:.5f} active_fraction={m['active_fraction']:.3f} health_ok={r['health']['ok']}")
            print(f"  {r['id']} mean_daily_gross_bp={d['mean_daily_gross_bp']:.3f} mean_daily_cost_bp={d['mean_daily_cost_bp']:.3f} "
                  f"mean_daily_net_bp={d['mean_daily_net_bp']:.3f} breakeven_cost_bp={d['breakeven_cost_bp']:.2f} "
                  f"annual_volatility={m['annual_volatility']:.5f}")
            print(f"  {r['id']} net_sharpe_at_cost_x0={c['0']:.4f} x1={c['1']:.4f} x2={c['2']:.4f} x3={c['3']:.4f}")
            print(f"  {r['id']} net_sharpe_by_third={th[0]:.3f} / {th[1]:.3f} / {th[2]:.3f} "
                  f"share_of_net_return_from_best_5_days={d['share_of_net_return_from_best_5_days']:.4f} "
                  f"max_drawdown={m['max_drawdown']:.4f} correlation_with_incumbent={corr}")
    print()
    print("Paired tests on the evaluator's daily net-return series (swarm stats sharpe_diff_test, annualised, ewc).")
    print("Two ids on a side = the equal-weight blend of the two daily series (the interaction test).")
    for name in PAIRED:
        print(f"[{name}]")
        for line in (HERE / "out" / name).read_text().splitlines():
            print("  " + line)


if __name__ == "__main__":
    main()
