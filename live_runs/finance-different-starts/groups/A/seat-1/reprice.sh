#!/usr/bin/env bash
# Stage r1e2. Paired Sharpe test of two replayed books priced at k times the cost rate, by the host's calculator.
#   SW="<your command prefix>" bash reprice.sh <key_a> <key_b> <k> "<label>"
# Keys are those of reprice.py (inc, rank3, lin2, lin3, lin4).  Appends one line to out/s2_paired_costmult.txt.
# The command prefix (with the seat key) is passed in the environment and is never written to a file.
set -euo pipefail
SEAT="C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-fin-starts-1/groups/A/seat-1"
A="$1"; B="$2"; K="$3"; LABEL="$4"
mkdir -p "$SEAT/out/paired"
PY="uv run --no-project --python 3.12 --with numpy --with scipy python"
KW="$SEAT/out/paired/kw_rp_${A}_${B}_x${K}.json"
RAW="$SEAT/out/paired/rp_${A}_minus_${B}_x${K}.json"
cd "$SEAT"
$PY "$SEAT/reprice.py" kwargs "$KW" "$A" "$B" "$K"
$SW stats sharpe_diff_test --file "$KW" > "$RAW"
rm -f "$KW"
uv run --no-project --python 3.12 python "$SEAT/paired_tools2.py" line "replay $A minus $B at cost x$K ($LABEL)" "$RAW" | tee -a "$SEAT/out/s2_paired_costmult.txt"
