"""Print the field lengths of a message file against the host's limits (subtask 300, result 2400, rationale 1500)."""
import json
import sys

for path in sys.argv[1:]:
    m = json.load(open(path, encoding="utf-8"))
    print(path, "| subtask", len(m["subtask"]), "/300 | result", len(m["result"]), "/2400 | rationale",
          len(m.get("rationale", "")), "/1500 | refs", len(m.get("refs", [])), "| tags", len(m.get("tags", [])))
    for q in (m.get("evidence") or {}).get("quotes", []):
        print("   quote len", len(q))
