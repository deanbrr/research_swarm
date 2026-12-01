#!/usr/bin/env bash
# Seat B.2, stage r1e2: `SW stats paired_sharpe_slice_length` on every argument file of r1e2/power/INDEX.txt;
# output r1e2/t09_power.txt = the inputs file followed by one line per call.  The seat key comes from $SWKEY.
set -u
SEAT="C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-fin-starts-1/groups/B/seat-2"
RUN="C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-fin-starts-1"
SWPY="C:/users/dean/ai_envs/swarm_research/swarm-research/scripts/swarm.py"
out="$SEAT/r1e2/t09_power.txt"
tr -d '\r' < "$SEAT/r1e2/t09_power_inputs.txt" > "$out"
printf '%s\n' "== SW stats paired_sharpe_slice_length (z 1.645, power 0.8, periods_per_year 252, incumbent level given) ==" >> "$out"
while IFS=$'\t' read -r name label; do
  [ -z "$name" ] && continue
  res=$(uv run "$SWPY" --run "$RUN" --key "$SWKEY" --stage r1e2 stats paired_sharpe_slice_length --file "$SEAT/r1e2/power/$name.json" 2>&1 | tr -d '\r\n' | sed 's/  */ /g')
  printf '%s | %s\n' "$label" "$res" >> "$out"
done < "$SEAT/r1e2/power/INDEX.txt"
cat "$out"
