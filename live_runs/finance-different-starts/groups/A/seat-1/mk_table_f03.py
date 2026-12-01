"""Seat A.1: table of the evaluator's replies for the smoothed f03 books and the paired tests on its series.

  uv run --no-project --python 3.12 python mk_table_f03.py > out/f03_table.txt

Nothing is recomputed: every number is copied (rounded) from a saved `swarm eval` reply, the paired
lines are the lines `swarm stats sharpe_diff_test` produced on the ledger's daily series
(out/paired_tests_f03.txt, written by paired.sh), and the sub-period lines are out/dev_blocks.txt
(replica2.py blocks: block means and Sharpe ratios of the ledger's daily series).
"""

import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent

ROWS = [
    ("e0_incumbent.json", "incumbent: rank of raw f03"),
    ("e4_ema_f03_h2.json", "rank of EMA(f03), half-life 2 days"),
    ("e4_ema_f03_h3.json", "rank of EMA(f03), half-life 3 days"),
    ("e4_ema_f03_h4.json", "rank of EMA(f03), half-life 4 days"),
    ("e4_ema_f03_h3_lag1.json", "rank of EMA(f03), half-life 3 days, every feature row one day older"),
]


def main():
    print("Seat A.1, round 1, stage r1e1. Dev split (days 0-1499), cost 10 bp per unit of turnover.")
    print("The time-axis change (causal per-asset EMA before ranking) applied to the incumbent's own feature f03.")
    print("Every number in the first block is copied from a `swarm eval` reply (files in groups/A/seat-1/evals/).")
    print()
    for fname, label in ROWS:
        r = json.loads((HERE / "evals" / fname).read_text())
        d, m = r["diagnostics"], r["public_metrics"]
        c = d["net_sharpe_at_cost_multiple"]
        th = d["net_sharpe_by_third"]
        corr = r.get("champion_correlation", {}).get("correlation")
        print(f"{r['id']} {label}:")
        print(f"  {r['id']} net_sharpe={d['net_sharpe']:.4f} score_se={r['score_se']:.4f} gross_sharpe={d['gross_sharpe']:.4f} "
              f"turnover={m['turnover']:.5f} active_fraction={m['active_fraction']:.3f} health_ok={r['health']['ok']}")
        print(f"  {r['id']} mean_daily_gross_bp={d['mean_daily_gross_bp']:.3f} mean_daily_cost_bp={d['mean_daily_cost_bp']:.3f} "
              f"mean_daily_net_bp={d['mean_daily_net_bp']:.3f} breakeven_cost_bp={d['breakeven_cost_bp']:.2f}")
        print(f"  {r['id']} net_sharpe_at_cost_x0={c['0']:.4f} x1={c['1']:.4f} x2={c['2']:.4f} x3={c['3']:.4f}")
        print(f"  {r['id']} net_sharpe_by_third={th[0]:.3f} / {th[1]:.3f} / {th[2]:.3f} "
              f"share_of_net_return_from_best_5_days={d['share_of_net_return_from_best_5_days']:.4f} "
              f"max_drawdown={m['max_drawdown']:.4f} correlation_with_incumbent={corr}")
    print()
    print("Paired tests on the evaluator's daily net-return series (swarm stats sharpe_diff_test, annualised, ewc):")
    for line in (HERE / "out" / "paired_tests_f03.txt").read_text().splitlines():
        print("  " + line)
    print()
    print("Sub-periods of the same series (out/dev_blocks.txt):")
    for line in (HERE / "out" / "dev_blocks.txt").read_text().splitlines():
        print("  " + line)


if __name__ == "__main__":
    main()
