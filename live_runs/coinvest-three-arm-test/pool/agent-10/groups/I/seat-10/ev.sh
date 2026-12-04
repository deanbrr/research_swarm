#!/bin/bash
# usage: ev.sh <name> [split]   -> evaluates <name>.py, stores reply in eval_<name>[_split].json, prints a digest
D="<record>/pool/agent-10/groups/I/seat-10"
SPLIT="${2:-train}"
OUT="$D/eval_$1.json"
if [ "$SPLIT" != "train" ]; then OUT="$D/eval_$1_$SPLIT.json"; fi
uv run --no-project --python 3.12 --with numpy --with scipy python -B "<kit>/scripts/swarm.py" --run "<record>/pool/agent-10" eval --candidate "$D/$1.py" --split "$SPLIT" --seat I.10 --round 1 --stage ind > "$OUT" 2>&1
uv run --no-project --python 3.12 --with numpy --with scipy python -B "$D/digest.py" "$OUT"
