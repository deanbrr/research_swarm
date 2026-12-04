#!/bin/bash
# usage: post.sh <msg name> ...
cd "<record>/pool/agent-01/groups/I/seat-1"
for NAME in "$@"; do
  echo "== $NAME"
  uv run --no-project --python 3.12 --with numpy --with scipy python -B "<kit>/scripts/swarm.py" --run "<record>/pool/agent-01" bb post --file "<record>/pool/agent-01/groups/I/seat-1/msgs/${NAME}.json" > "msgs/${NAME}.reply.json" 2>&1
  head -c 900 "msgs/${NAME}.reply.json"; echo
done
