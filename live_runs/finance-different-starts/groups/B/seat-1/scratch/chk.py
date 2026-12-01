"""Seat B.1: check a message file before posting (valid JSON, field lengths)."""
import json
import sys

for p in sys.argv[1:]:
    m = json.load(open(p, encoding="utf-8"))
    print(p.split("/")[-1], "kind=%s subtask=%d/300 result=%d/2400 rationale=%d refs=%d" % (
        m["kind"], len(m["subtask"]), len(m["result"]), len(m.get("rationale", "")), len(m.get("refs", []))))
    for q in (m.get("evidence") or {}).get("quotes", []):
        print("   quote len", len(q))
