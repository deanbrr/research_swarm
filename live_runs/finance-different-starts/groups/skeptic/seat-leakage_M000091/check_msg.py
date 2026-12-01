"""Pre-flight for a blackboard message of this seat: field lengths against the host's limits and
every evidence quote verbatim in the artifact. Usage: python -I check_msg.py <message.json> <run dir>
"""
import json
import sys

msg = json.load(open(sys.argv[1], encoding="utf-8"))
run = sys.argv[2].rstrip("/")
for field, limit in (("subtask", 300), ("result", 2400), ("rationale", 1500)):
    n = len(msg.get(field, ""))
    print("%-9s %4d chars (limit %d) %s" % (field, n, limit, "ok" if n <= limit else "TOO LONG by %d" % (n - limit)))
print("refs: %d (limit 32); tags: %d (limit 12)" % (len(msg.get("refs", [])), len(msg.get("tags", []))))
ev = msg.get("evidence", {})
if "artifact" in ev:
    text = open(run + "/" + ev["artifact"], encoding="utf-8").read()
    for q in ev.get("quotes", []):
        print("quote %3d chars, occurrences in artifact: %d | %s" % (len(q), text.count(q), q[:70]))
missing = [r for r in msg.get("refs", []) if not r.startswith("file:") and r not in msg.get("rationale", "")]
print("refs not named in the rationale:", missing)
