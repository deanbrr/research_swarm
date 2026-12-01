#!/usr/bin/env bash
# Seat B.2, stage r1e2: lint, then score candidates on a split and keep each reply as r1e2/evals/<name>[_SELECTION].json
# usage: bash r1e2/run_eval.sh <split> <name> [<name> ...]     (name = file in r1e2/cands without .py)
# The seat key is read from the environment variable SWKEY: it is never written into this file.
set -u
SEAT="C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-fin-starts-1/groups/B/seat-2"
RUN="C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-fin-starts-1"
SWPY="C:/users/dean/ai_envs/swarm_research/swarm-research/scripts/swarm.py"
split="$1"; shift
mkdir -p "$SEAT/r1e2/evals"
for name in "$@"; do
  cand="$SEAT/r1e2/cands/$name.py"
  lint=$(uv run "$SWPY" --run "$RUN" --key "$SWKEY" --stage r1e2 lint --candidate "$cand" 2>&1 | tr -d '\r\n ')
  case "$lint" in
    *'"clean":true'*) ;;
    *) echo "$name: LINT NOT CLEAN: $lint"; continue ;;
  esac
  suffix=""
  if [ "$split" != "train" ]; then suffix="_SELECTION"; fi
  uv run "$SWPY" --run "$RUN" --key "$SWKEY" --stage r1e2 eval --candidate "$cand" --split "$split" --seat B.2 --round 1 > "$SEAT/r1e2/evals/$name$suffix.json" 2> "$SEAT/r1e2/evals/$name$suffix.err"
  echo "$name: exit $? -> r1e2/evals/$name$suffix.json ($(wc -c < "$SEAT/r1e2/evals/$name$suffix.json") bytes)"
done
