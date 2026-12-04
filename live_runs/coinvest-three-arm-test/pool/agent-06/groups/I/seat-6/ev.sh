#!/usr/bin/env bash
# ev.sh <candidate.py> : lint, dev eval, compact summary. Full reply kept in eval_<name>.json
set -u
D="<record>/pool/agent-06/groups/I/seat-6"
PY="uv run --no-project --python 3.12 --with numpy --with scipy python -B"
SWP="<kit>/scripts/swarm.py"
RUN="<record>/pool/agent-06"
name=$(basename "$1" .py)
$PY "$SWP" --run "$RUN" lint --candidate "$D/$1" > "$D/lint_$name.json" 2>&1
grep -q '"clean": true' "$D/lint_$name.json" || { echo "LINT FAILED"; cat "$D/lint_$name.json"; exit 1; }
$PY "$SWP" --run "$RUN" eval --candidate "$D/$1" --split train --seat I.6 --round 1 --stage ind > "$D/eval_$name.json" 2>&1
$PY - "$D/eval_$name.json" <<'PYEOF'
import json, sys
e = json.load(open(sys.argv[1]))
if not e.get("valid"):
    print("INVALID", e.get("error"), e.get("policy_violations"), e.get("stderr_tail"))
    sys.exit(0)
d = e["diagnostics"]
print(e["id"], e["cand_id"], "health", e["health"]["ok"], "score %.6f se %.6f" % (e["public_score"], e["score_se"]))
print("auc %.4f log %.4f calib icpt %.3f slope %.3f meanp %.4f" % (d["auc"], d["log_score"], d["calibration"]["intercept"], d["calibration"]["slope"], d["calibration"]["mean_probability"]))
print("by year", {k: round(v, 4) for k, v in d["brier_by_year"].items()})
print("champion corr", e["champion_correlation"]["correlation"], "twins", e.get("behaviour_twins"))
PYEOF
