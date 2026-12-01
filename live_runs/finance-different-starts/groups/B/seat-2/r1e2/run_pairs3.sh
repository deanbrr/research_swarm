#!/usr/bin/env bash
# Seat B.2, stage r1e2: run `SW stats sharpe_diff_test` on every argument file listed in r1e2/pairs3/INDEX.txt
# and keep the raw replies, one line per test, in r1e2/paired_raw3.txt.  The seat key comes from $SWKEY.
set -u
SEAT="C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-fin-starts-1/groups/B/seat-2"
RUN="C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-fin-starts-1"
SWPY="C:/users/dean/ai_envs/swarm_research/swarm-research/scripts/swarm.py"
out="$SEAT/r1e2/paired_raw3.txt"
: > "$out"
while IFS=$'\t' read -r name src period; do
  [ -z "$name" ] && continue
  res=$(uv run "$SWPY" --run "$RUN" --key "$SWKEY" --stage r1e2 stats sharpe_diff_test --file "$SEAT/r1e2/pairs3/$name.json" 2>&1 | tr -d '\r\n' | sed 's/  */ /g')
  printf '%s\t%s\t%s\n' "$name" "$src" "$res" >> "$out"
done < "$SEAT/r1e2/pairs3/INDEX.txt"
wc -l "$out"
