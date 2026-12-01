#!/usr/bin/env bash
# Stage r1e2. Paired Sharpe test on the evaluator's daily series, by the host's calculator, optionally by third.
#   SW="<your command prefix>" bash paired2.sh <challenger ids> <incumbent ids> "<label>" [thirds]
# <ids>: one evaluation id, or several separated by commas (equal-weight blend of their daily net returns).
# Appends lines to $PAIRED_OUT (default out/paired_tests_s2.txt) and keeps the raw replies in out/paired/.
# The command prefix (with the seat key) is passed in the environment and is never written to a file.
set -euo pipefail
SEAT="C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-fin-starts-1/groups/A/seat-1"
A="$1"; B="$2"; LABEL="$3"; MODE="${4:-all}"
mkdir -p "$SEAT/out/paired"
PY="uv run --no-project --python 3.12 python"
OUT="${PAIRED_OUT:-$SEAT/out/paired_tests_s2.txt}"
TAG="$(echo "${A}_minus_${B}" | tr ',' '+')"
one () {  # $1 = file-safe key, $2 = text for the line, $3 $4 = optional day range (first, stop)
  local KW="$SEAT/out/paired/kw_${TAG}_$1.json"
  local RAW="$SEAT/out/paired/${TAG}_$1.json"
  if [ -n "${3:-}" ]; then
    $PY "$SEAT/paired_tools2.py" kwargs "$KW" "$A" "$B" "$3" "$4"
  else
    $PY "$SEAT/paired_tools2.py" kwargs "$KW" "$A" "$B"
  fi
  $SW stats sharpe_diff_test --file "$KW" > "$RAW"
  rm -f "$KW"
  $PY "$SEAT/paired_tools2.py" line "$A minus $B ($LABEL; $2)" "$RAW" | tee -a "$OUT"
}
one "all" "days 0-1499"
if [ "$MODE" = "thirds" ]; then
  one "third1" "third 1, days 0-499" 0 500
  one "third2" "third 2, days 500-999" 500 1000
  one "third3" "third 3, days 1000-1499" 1000 1500
fi
