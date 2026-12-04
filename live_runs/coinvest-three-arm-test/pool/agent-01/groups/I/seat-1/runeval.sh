#!/bin/bash
# usage: runeval.sh <variant name> [split]   -> evals/<name>.json and a one-line digest
cd "<record>/pool/agent-01/groups/I/seat-1"
NAME="$1"; SPLIT="${2:-train}"
OUT="evals/${NAME}_${SPLIT}.json"
uv run --no-project --python 3.12 --with numpy --with scipy python -B "<kit>/scripts/swarm.py" --run "<record>/pool/agent-01" eval --candidate "<record>/pool/agent-01/groups/I/seat-1/cands/${NAME}.py" --split "$SPLIT" --seat I.1 --round 1 --stage ind > "$OUT" 2>&1
uv run --no-project --python 3.12 --with numpy --with scipy python -B - "$OUT" << 'PY'
import json, sys
d = json.load(open(sys.argv[1]))
if "error" in d and d.get("id") is None:
    print(json.dumps(d)[:1500]); sys.exit()
dg = d.get("diagnostics") or {}
cal = dg.get("calibration") or {}
print(d.get("id"), "valid", d.get("valid"), "health", (d.get("health") or {}).get("ok"), "score", d.get("public_score"), "se", d.get("score_se"),
      "auc", dg.get("auc"), "cal_slope", cal.get("slope"), "cal_icpt", cal.get("intercept"), "logscore", dg.get("log_score"))
tw = d.get("behaviour_twins"); cc = d.get("champion_correlation")
print("  champion_corr", (cc or {}).get("correlation"), "twins", tw, "err", d.get("error"), "feedback", d.get("feedback"), "looks", d.get("selection_looks_left", d.get("looks_left")))
PY
