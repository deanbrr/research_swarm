"""Seat A.1: PRIVATE replica scans, part 2 (after the selection look of the f01 book).

Nothing this file prints is a score.  It reuses replica.py (validated against the evaluator's own
daily series of the incumbent to 3.5e-18) and scans the SAME time-axis change on other inputs.

  uv run --no-project --python 3.12 --with numpy --with scipy python replica2.py f03scan
  uv run --no-project --python 3.12 --with numpy --with scipy python replica2.py blocks <eval_id> [<eval_id> ...]
"""

import json
import pathlib
import sys

import numpy as np

import replica as R

HERE = pathlib.Path(__file__).resolve().parent


def module_from(feature, half_life, lag=0, name="cand_g"):
    src = (HERE / "cand" / "ema_rank_template.py").read_text()
    src = (src.replace("__FEATURE__", str(int(feature))).replace("__HALF_LIFE__", repr(float(half_life)))
           .replace("__LAG__", str(int(lag))))
    mod = type(sys)(name)
    exec(compile(src, f"<ema_rank f{feature:02d} h={half_life} lag={lag}>", "exec"), mod.__dict__)
    return mod


def cmd_f03scan():
    feats, rets = R.load_data()
    print("PRIVATE REPLICA SCAN (seat A.1), part 2. Not scores: a way to choose what to send to the evaluator.")
    print("book: rank of a causal per-asset EMA of f03 (cand/ema_rank_template.py, FEATURE = 3), gross 1, 1500 dev days")
    inc = R.summary(R.run(R.load_module(HERE.parent.parent.parent / "candidates" / "ed42f8a4f1e8" / "strategy.py", "inc").positions,
                          feats, rets))
    print(R.fmt_row("incumbent", inc))
    grid = [0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 7, 8, 10, 13, 16, 21]
    out = {}
    for h in grid:
        s = R.summary(R.run(module_from(3, h).positions, feats, rets))
        out[h] = s
        print(R.fmt_row(f"h={h}", s))
    print()
    print("paired test against the incumbent (replica series, kit sharpe_diff_test, annualised), at cost x1 and x2:")
    for h in grid:
        r1 = R.sharpe_diff_test(out[h]["net"], inc["net"], periods_per_year=252.0)
        print(f"  h={h:>5}: x1 delta={r1['delta']:+.4f} se={r1['se']:.4f} z={r1['z']:+.2f}")
    print()
    print("paired test, each half-life against the next shorter one:")
    prev_h = None
    for h in grid:
        if prev_h is not None:
            r = R.sharpe_diff_test(out[h]["net"], out[prev_h]["net"], periods_per_year=252.0)
            print(f"  h={h:>5} vs h={prev_h:>5}: delta={r['delta']:+.4f} se={r['se']:.4f} z={r['z']:+.2f}")
        prev_h = h
    print()
    print("one extra day of lag on every feature row (LAG=1):")
    for h in (2, 3, 4, 5):
        s = R.summary(R.run(module_from(3, h, 1).positions, feats, rets))
        r = R.sharpe_diff_test(s["net"], out[h]["net"], periods_per_year=252.0)
        print(R.fmt_row(f"h={h} lag1", s))
        print(f"            lagged minus unlagged: delta={r['delta']:+.4f} se={r['se']:.4f} z={r['z']:+.2f}; "
              f"gross_bp ratio={s['gross_bp'] / out[h]['gross_bp']:.3f}")


def cmd_blocks(eval_ids):
    """Sub-period view of the EVALUATOR's daily series (ledger/series/<id>.json): 250-day and 100-day blocks."""
    series_dir = HERE.parent.parent.parent / "ledger" / "series"
    print("Sub-periods of the evaluator's daily net-return series on the dev split (annualised Sharpe = mean / sd(n-1) * sqrt(252)).")
    for eid in eval_ids:
        x = np.asarray(json.loads((series_dir / f"{eid}.json").read_text())["unit_scores"], dtype=float)
        b250 = " ".join(f"{R.sharpe(x[i:i + 250]):+.2f}" for i in range(0, len(x), 250))
        b100 = " ".join(f"{R.sharpe(x[i:i + 100]):+.2f}" for i in range(0, len(x), 100))
        m100 = " ".join(f"{x[i:i + 100].mean() * 1e4:+.1f}" for i in range(0, len(x), 100))
        print(f"{eid}: n={len(x)} whole_period_sharpe={R.sharpe(x):.4f}")
        print(f"{eid}: sharpe_by_250_day_block= {b250}")
        print(f"{eid}: sharpe_by_100_day_block= {b100}")
        print(f"{eid}: mean_net_bp_by_100_day_block= {m100}")
        print(f"{eid}: last_60_days_sharpe={R.sharpe(x[-60:]):+.2f} last_125_days_sharpe={R.sharpe(x[-125:]):+.2f} "
              f"negative_100_day_blocks={sum(1 for i in range(0, len(x), 100) if x[i:i + 100].mean() < 0)}_of_{len(range(0, len(x), 100))}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "f03scan":
        cmd_f03scan()
    elif cmd == "blocks":
        cmd_blocks(sys.argv[2:])
    else:
        raise SystemExit(f"unknown command {cmd}")
