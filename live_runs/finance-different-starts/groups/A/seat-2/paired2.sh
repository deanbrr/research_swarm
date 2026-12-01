#!/usr/bin/env bash
# usage: SWKEY=<seat key> SWSTAGE=<stage id> PAIRED_OUT=<file> paired2.sh <challenger eval> <incumbent eval> <label> <lo:hi> ...
# Like paired.sh, for arbitrary windows of days lo..hi-1; appends one line per window to $PAIRED_OUT
# (default out/paired_tests_s2.txt).  The seat key comes from the environment and is never written to a file.
set -u
SEAT="C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-fin-starts-1/groups/A/seat-2"
RUN="C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-fin-starts-1"
KIT="C:/users/dean/ai_envs/swarm_research/swarm-research"
chal="$1"; inc="$2"; label="$3"; shift 3
out="${PAIRED_OUT:-out/paired_tests_s2.txt}"
cd "$SEAT" || exit 1
uv run --no-project --python 3.12 python mk_pairs2.py "$chal" "$inc" "$label" "$@" > /dev/null || exit 1
for w in "$@"; do
  lo="${w%%:*}"; hi="${w##*:}"
  part=$(printf "w%04d_%04d" "$lo" "$hi")
  uv run "$KIT/scripts/swarm.py" --run "$RUN" --key "$SWKEY" --stage "$SWSTAGE" stats sharpe_diff_test --file "pairs/${label}_${part}.json" > "pairs/${label}_${part}.out.json" 2>&1
  uv run --no-project --python 3.12 python fmt_pair.py "pairs/${label}_${part}.out.json" "$label" "$part" "$chal" "$inc" | tee -a "$out"
done
