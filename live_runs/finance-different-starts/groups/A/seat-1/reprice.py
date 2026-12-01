"""Seat A.1, stage r1e2: paired tests at 0, 2 and 3 times the cost rate, by replaying candidates and re-pricing.

The evaluator returns the whole-period net Sharpe at 0, 1, 2, 3 times the cost rate (diagnostics) but keeps
the daily series at the stated cost only.  This file replays a candidate file on the public dev data with the
scoring arithmetic of PROBLEM.md (replica.py, checked against the evaluator's daily series to 1e-17), and
prices the same book at k times the cost rate: net_k[t] = gross[t] - k * 0.0010 * turnover[t].

  python reprice.py check
      for every file below and k = 0, 1, 2, 3: the replayed Sharpe next to the evaluator's own
      net_sharpe_at_cost_multiple from the saved reply.  They must agree, or the replay is not the evaluator's book.
  python reprice.py kwargs <out.json> <key_a> <key_b> <k>
      writes the keyword arguments for `swarm stats sharpe_diff_test --file <out.json>` (challenger = key_a,
      incumbent = key_b, both priced at k times the cost rate).  The test itself is run by the host's calculator.
"""

import json
import pathlib
import sys

import numpy as np

import replica as R

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent.parent

BOOKS = {  # key: (candidate file, saved evaluator reply, label)
    "inc": (ROOT / "candidates" / "ed42f8a4f1e8" / "strategy.py", "e0_incumbent.json", "incumbent, rank of raw f03 (E000004)"),
    "rank3": (HERE / "cand" / "ema_f03_h3.py", "e4_ema_f03_h3.json", "rank on EMA(f03) h=3 (E000032)"),
    "lin2": (HERE / "cand" / "zema_f03_h2.py", "s2_zema_f03_h2.json", "linear on EMA(f03) h=2 (E000058)"),
    "lin3": (HERE / "cand" / "zema_f03_h3.py", "s2_zema_f03_h3.json", "linear on EMA(f03) h=3 (E000054)"),
    "lin4": (HERE / "cand" / "zema_f03_h4.py", "s2_zema_f03_h4.json", "linear on EMA(f03) h=4 (E000059)"),
}

_cache = {}


def replay(key):
    if key not in _cache:
        feats, rets = R.load_data()
        mod = R.load_module(BOOKS[key][0], "rp_" + key)
        res = R.run(mod.positions, feats, rets)
        _cache[key] = (res["gross"], res["turn"])
    return _cache[key]


def net(key, k):
    gross, turn = replay(key)
    return gross - k * R.COST * turn


def cmd_check():
    print("Replay of each candidate file on the public dev data, priced at k times the cost rate, next to the")
    print("evaluator's own net_sharpe_at_cost_multiple (saved `swarm eval` replies in groups/A/seat-1/evals/).")
    worst = 0.0
    for key, (path, reply, label) in BOOKS.items():
        ev = json.loads((HERE / "evals" / reply).read_text())["diagnostics"]["net_sharpe_at_cost_multiple"]
        parts = []
        for k in (0, 1, 2, 3):
            s = R.sharpe(net(key, k))
            worst = max(worst, abs(s - ev[str(k)]))
            parts.append(f"x{k} replay={s:.10f} evaluator={ev[str(k)]:.10f}")
        print(f"{label}: " + " | ".join(parts))
    print(f"largest |replay - evaluator| over all files and cost multiples = {worst:.3e}")


def cmd_kwargs(out, key_a, key_b, k):
    a, b = net(key_a, k), net(key_b, k)
    pathlib.Path(out).write_text(json.dumps({"challenger": a.tolist(), "incumbent": b.tolist(), "periods_per_year": 252.0}))


if __name__ == "__main__":
    if sys.argv[1] == "check":
        cmd_check()
    elif sys.argv[1] == "kwargs":
        cmd_kwargs(sys.argv[2], sys.argv[3], sys.argv[4], float(sys.argv[5]))
    else:
        raise SystemExit("unknown command")
