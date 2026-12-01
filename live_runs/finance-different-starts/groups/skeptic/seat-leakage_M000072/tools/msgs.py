import sys, json
d = json.load(sys.stdin)
if "error" in d:
    print("ERROR:", d["error"])
for m in d.get("messages", []):
    print("=" * 100)
    print(m["id"], m["kind"], m.get("status"), "round", m.get("round"), "channel", m.get("channel"))
    print("SUBTASK:", m.get("subtask"))
    print("RESULT:", m.get("result"))
    print("RATIONALE:", m.get("rationale"))
    print("REFS:", m.get("refs"))
    ev = m.get("evidence") or {}
    keep = {k: v for k, v in ev.items() if k not in ("metrics",)}
    print("EVIDENCE:", json.dumps(keep)[:1500])
    print("VERDICTS:", json.dumps(m.get("verdicts"))[:800])
