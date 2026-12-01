#!/usr/bin/env bash
# Seat B.1: paired sharpe_diff_test (full period and thirds) of two of this seat's dev evaluations.
# usage: bash scratch/sdt.sh <challenger eval id> "<challenger label>" <incumbent eval id> "<incumbent label>"
# The seat key is taken from the environment variable SWKEY (never written to a file).
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"
RUN="C:/Users/dean/AppData/Local/Temp/claude/1b030bbe79bec697/e724a351-4354-4373-9597-0d2ee4609642/scratchpad/e2e/run-fin-starts-1"
CH="$1"; CHL="$2"; IN="$3"; INL="$4"
OUT="$HERE/out/sdt_${CH}_vs_${IN}.txt"
uv run --no-project --with numpy python "$HERE/scratch/mkpairs.py" "$CH" "$IN" "$HERE/scratch/pairs" > /dev/null
: > "$OUT"
for p in full third1 third2 third3; do
  echo "== sharpe_diff_test challenger=${CH} (${CHL}) incumbent=${IN} (${INL}) period=${p} ==" >> "$OUT"
  uv run "C:/users/dean/ai_envs/swarm_research/swarm-research/scripts/swarm.py" --run "$RUN" --key "$SWKEY" --stage r1e2 stats sharpe_diff_test --file "$HERE/scratch/pairs/pair_${CH}_vs_${IN}_${p}.json" >> "$OUT" 2>&1
done
grep -E '"(delta|se|z)"|period=' "$OUT" | tr -d '\n' | sed 's/== sharpe/\n== sharpe/g'; echo
