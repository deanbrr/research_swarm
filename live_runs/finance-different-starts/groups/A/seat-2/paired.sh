#!/usr/bin/env bash
# usage: SWKEY=<seat key> SWSTAGE=<stage id> paired.sh <challenger eval id> <incumbent eval id> <label> [parts...]
# Runs `swarm stats sharpe_diff_test` on the evaluator's daily series of two dev evaluations and appends one
# line per test to out/paired_tests.txt.  Default parts: all third1 third2 third3 (thirds of 500 days);
# b0250 .. b1250 are the 250-day blocks starting at that day.
# The seat key is taken from the environment and is never written to a file.
set -u
SEAT="C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-fin-starts-1/groups/A/seat-2"
RUN="C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-fin-starts-1"
KIT="C:/users/dean/ai_envs/swarm_research/swarm-research"
chal="$1"; inc="$2"; label="$3"; shift 3
parts="${*:-all third1 third2 third3}"
cd "$SEAT" || exit 1
uv run --no-project --python 3.12 python mk_pairs.py "$chal" "$inc" "$label" > /dev/null || exit 1
for part in $parts; do
  uv run "$KIT/scripts/swarm.py" --run "$RUN" --key "$SWKEY" --stage "$SWSTAGE" stats sharpe_diff_test --file "pairs/${label}_${part}.json" > "pairs/${label}_${part}.out.json" 2>&1
  uv run --no-project --python 3.12 python fmt_pair.py "pairs/${label}_${part}.out.json" "$label" "$part" "$chal" "$inc" | tee -a out/paired_tests.txt
done
