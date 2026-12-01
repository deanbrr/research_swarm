"""Helpers for paired comparisons on the EVALUATOR's daily series (seat A.1).

  python paired_tools.py kwargs <challenger_eval_id> <incumbent_eval_id> <out.json>
      writes the keyword arguments for `swarm stats sharpe_diff_test --file <out.json>`:
      the two daily net-return series of the ledger, in day order, annualised with 252.
  python paired_tools.py line <label> <stats_output.json>
      prints one line with the numbers of the stats reply (nothing is recomputed here).

The test itself is always run by the host's calculator (`swarm stats`), never by this file.
"""

import json
import pathlib
import sys

SERIES = pathlib.Path("C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/"
                      "scratchpad/e2e/run-fin-starts-1/ledger/series")


def series(eval_id):
    doc = json.loads((SERIES / f"{eval_id}.json").read_text())
    ids, vals = doc["unit_ids"], doc["unit_scores"]
    assert ids == sorted(ids) and len(ids) == len(vals), "series not in day order"
    return ids, vals


def main():
    cmd = sys.argv[1]
    if cmd == "kwargs":
        ids_a, a = series(sys.argv[2])
        ids_b, b = series(sys.argv[3])
        assert ids_a == ids_b, "the two series do not cover the same days"
        pathlib.Path(sys.argv[4]).write_text(json.dumps({"challenger": a, "incumbent": b, "periods_per_year": 252.0}))
    elif cmd == "line":
        r = json.loads(pathlib.Path(sys.argv[3]).read_text())["result"]
        note = f" note={r['note']}" if r.get("note") else ""
        print(f"{sys.argv[2]}: sharpe_challenger={r['challenger']:.4f} sharpe_incumbent={r['incumbent']:.4f} "
              f"delta={r['delta']:+.4f} se={r['se']:.4f} z={r['z']:+.2f} p_one_sided={r['p_one_sided']:.4g} "
              f"n={r['n']} method={r['method']}{note}")
    else:
        raise SystemExit(f"unknown command {cmd}")


if __name__ == "__main__":
    main()
