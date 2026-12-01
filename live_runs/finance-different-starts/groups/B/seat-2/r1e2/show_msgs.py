import sys, json
d = json.load(open(sys.argv[1], encoding="utf-8"))
for m in d.get("messages", []):
    print("=" * 100)
    print(m["id"], m["kind"], m["status"], "author", m.get("author"), "refs", m.get("refs"), "cited_by", m.get("cited_by"))
    print("Q:", m["subtask"])
    print("R:", m["result"])
    print("WHY:", m.get("rationale"))
    ev = m.get("evidence") or {}
    keep = {k: v for k, v in ev.items() if k not in ("metrics",)}
    print("EVIDENCE:", json.dumps(keep)[:700])
    if "metrics" in ev:
        print("METRICS:", json.dumps(ev["metrics"]))
    if m.get("verdicts"):
        print("VERDICTS:", m["verdicts"])
    print("TAGS:", m.get("tags"))
print("BUDGET:", d.get("reading_budget"))
