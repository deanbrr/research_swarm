"""Seat B.1: build the argument files for `SW stats sharpe_diff_test` from the evaluator's own daily
series (ledger/series/<eval id>.json), for the full dev period and for each third.

usage: uv run --with numpy python mkpairs.py <challenger eval id> <incumbent eval id> <out dir>
Writes <out dir>/pair_<chal>_vs_<inc>_{full,third1,third2,third3}.json
"""
import json
import pathlib
import sys

RUN = pathlib.Path(__file__).resolve().parents[4]
chal, inc, out = sys.argv[1], sys.argv[2], pathlib.Path(sys.argv[3])


def series(eid):
    d = json.loads((RUN / "ledger" / "series" / (eid + ".json")).read_text())
    return d["unit_ids"], d["unit_scores"]


ua, a = series(chal)
ub, b = series(inc)
assert ua == ub, "unit ids differ"
n = len(a)
k = n // 3
for nm, lo, hi in (("full", 0, n), ("third1", 0, k), ("third2", k, 2 * k), ("third3", 2 * k, n)):
    p = out / ("pair_%s_vs_%s_%s.json" % (chal, inc, nm))
    p.write_text(json.dumps({"challenger": a[lo:hi], "incumbent": b[lo:hi], "periods_per_year": 252.0}))
    print(p.name, hi - lo)
