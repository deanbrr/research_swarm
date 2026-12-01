#!/usr/bin/env bash
# Paired Sharpe test of two evaluations on the evaluator's daily series, by the host's calculator.
#   SW="<your command prefix>" bash paired.sh <challenger_eval_id> <incumbent_eval_id> "<label>"
# Appends one line to out/paired_tests.txt and keeps the raw reply in out/paired/.
# The command prefix (with the seat key) is passed in the environment and is never written to a file.
set -euo pipefail
SEAT="C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-fin-starts-1/groups/A/seat-1"
A="$1"; B="$2"; LABEL="$3"
mkdir -p "$SEAT/out/paired"
KW="$SEAT/out/paired/kw_${A}_${B}.json"
RAW="$SEAT/out/paired/${A}_minus_${B}.json"
PY="uv run --no-project --python 3.12 python"
$PY "$SEAT/paired_tools.py" kwargs "$A" "$B" "$KW"
$SW stats sharpe_diff_test --file "$KW" > "$RAW"
rm -f "$KW"
# out/paired_tests.txt and out/plateau_table.txt are cited by posted messages (M000015, M000016, M000017) and are
# frozen: later tests go to another file (default out/paired_tests_more.txt, or $PAIRED_OUT).
OUT="${PAIRED_OUT:-$SEAT/out/paired_tests_more.txt}"
$PY "$SEAT/paired_tools.py" line "$A minus $B ($LABEL)" "$RAW" | tee -a "$OUT"
