"""Stage r1e2 helpers for paired comparisons on the EVALUATOR's daily series (seat A.1).

Only this seat's own evaluations are read (ids passed on the command line).  The test itself is always run
by the host's calculator (`swarm stats sharpe_diff_test`), never by this file.

  python paired_tools2.py kwargs <out.json> <challenger ids, comma separated> <incumbent ids, comma separated> [<first> <stop>]
      writes the keyword arguments for `swarm stats sharpe_diff_test --file <out.json>`.
      One id on a side: that evaluation's daily net-return series.  Several ids on a side: the equal-weight
      average of their daily net returns (a blend of the books, used for the interaction test).
      <first> <stop>: restrict to days first <= day < stop (positions in the 1500-day dev series).
  python paired_tools2.py line <label> <stats_output.json>
      prints one line with the numbers of the stats reply (nothing is recomputed here).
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


def blend(id_list):
    all_ids, cols = None, []
    for e in id_list:
        ids, vals = series(e)
        if all_ids is None:
            all_ids = ids
        assert ids == all_ids, "the series do not cover the same days"
        cols.append(vals)
    n = len(cols)
    return all_ids, [sum(c[i] for c in cols) / n for i in range(len(all_ids))]


def main():
    cmd = sys.argv[1]
    if cmd == "kwargs":
        out = sys.argv[2]
        ids_a, a = blend(sys.argv[3].split(","))
        ids_b, b = blend(sys.argv[4].split(","))
        assert ids_a == ids_b, "the two sides do not cover the same days"
        if len(sys.argv) > 5:
            first, stop = int(sys.argv[5]), int(sys.argv[6])
            a, b = a[first:stop], b[first:stop]
        pathlib.Path(out).write_text(json.dumps({"challenger": a, "incumbent": b, "periods_per_year": 252.0}))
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
