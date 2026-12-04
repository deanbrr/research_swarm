#!/usr/bin/env bash
# Usage: ev.sh <candidate name> [split]   -> runs lint + eval, saves the reply, prints a compact summary
set -u
HERE="<record>/pool/agent-05/groups/I/seat-5"
SW=(uv run --no-project --python 3.12 --with numpy --with scipy python -B "<kit>/scripts/swarm.py" --run "<record>/pool/agent-05")
NAME="$1"
SPLIT="${2:-train}"
CAND="$HERE/cands/$NAME/candidate.py"
OUT="$HERE/evals_${NAME}_${SPLIT}.json"
"${SW[@]}" lint --candidate "$CAND" > "$HERE/lint_${NAME}.json" 2>&1
if ! grep -q '"clean": true' "$HERE/lint_${NAME}.json"; then echo "LINT FAILED"; cat "$HERE/lint_${NAME}.json"; exit 1; fi
"${SW[@]}" eval --candidate "$CAND" --split "$SPLIT" --seat I.5 --round 1 --stage ind > "$OUT" 2>&1
uv run --no-project --python 3.12 --with numpy --with scipy python -B "$HERE/summ.py" "$OUT" "$NAME"
