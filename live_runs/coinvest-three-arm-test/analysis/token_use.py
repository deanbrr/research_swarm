"""Token use per agent of a workflow, from its transcripts.

    python -B token_use.py <transcript dir>

Each assistant message in a transcript carries a ``usage`` block; a message that spans several lines is counted once
(by its id).  Prints one row per agent and the totals: fresh input, cache writes, cache reads, output.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

FIELDS = ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens")


def main(argv: list[str]) -> int:
    folder = Path(argv[1])
    labels: dict[str, str] = {}
    journal = folder / "journal.jsonl"
    if journal.is_file():
        for line in journal.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if row.get("type") == "started" and row.get("agentId"):
                labels[row["agentId"]] = row.get("label", "")
    rows = []
    for path in sorted(folder.glob("agent-*.jsonl")):
        agent_id = path.stem.replace("agent-", "")
        seen: dict[str, dict] = {}
        first = last = None
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                stamp = row.get("timestamp")
                if stamp:
                    first = first or stamp
                    last = stamp
                message = row.get("message") or {}
                usage = message.get("usage")
                if row.get("type") == "assistant" and isinstance(usage, dict):
                    seen[message.get("id") or row.get("uuid")] = usage   # the last line of a message has its final usage
        total = {f: sum(int(u.get(f) or 0) for u in seen.values()) for f in FIELDS}
        rows.append({"agent": labels.get(agent_id, agent_id), "id": agent_id, "responses": len(seen), "first": first, "last": last, **total,
                     "all": sum(total.values())})
    rows.sort(key=lambda r: r["agent"])
    out = {"agents": rows, "total": {f: sum(r[f] for r in rows) for f in FIELDS + ("all",)}}
    json.dump(out, sys.stdout, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
