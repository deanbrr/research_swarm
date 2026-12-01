import sys, json
d = json.load(open(sys.argv[1], encoding="utf-8"))
n = int(sys.argv[2]) if len(sys.argv) > 2 else 300
for h in d.get("hits", []):
    ev = h.get("evidence") or {}
    extra = ""
    if "eval_id" in ev:
        extra = " [%s %s %s]" % (ev.get("eval_id"), ev.get("split"), ev.get("score"))
    print(h["id"], h["kind"], h["status"], "ch", h.get("channel"), "cited", h.get("cited_by"), extra)
    print("   Q:", h["subtask"][:n])
    print("   R:", h["result"][:n].replace("\n", " "))
print("count", d.get("count"), "|", d.get("note"))
