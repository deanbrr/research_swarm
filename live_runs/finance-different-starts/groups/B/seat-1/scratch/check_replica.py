"""Seat B.1: does the private replica reproduce the evaluator's daily series?

usage: uv run --with numpy python check_replica.py <eval id> <replica npz> [...pairs]
Prints the largest absolute difference between the evaluator's daily net returns
(ledger/series/<eval id>.json) and the replica's.
"""
import json
import pathlib
import sys

import numpy as np

RUN = pathlib.Path(__file__).resolve().parents[4]
args = sys.argv[1:]
for eid, npz in zip(args[0::2], args[1::2]):
    ev = np.array(json.loads((RUN / "ledger" / "series" / (eid + ".json")).read_text())["unit_scores"], dtype=float)
    rp = np.load(npz)["net"]
    print("%s vs %s: n=%d max_abs_diff_of_daily_net_return=%.3e (largest |daily net return| = %.4e)" % (
        eid, pathlib.Path(npz).name, len(ev), np.abs(ev - rp).max(), np.abs(ev).max()))
