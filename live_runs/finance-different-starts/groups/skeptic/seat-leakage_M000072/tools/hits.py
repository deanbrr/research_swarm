import sys, json
d = json.load(sys.stdin)
if "error" in d:
    print("ERROR:", d["error"])
for h in d.get("hits", []):
    ev = h.get("evidence") or {}
    print(h["id"], h["kind"], h.get("status"), h.get("channel"), ev.get("eval_id", ""), ev.get("split", ""), "|", h["subtask"][:200])
print("count", d.get("count"))
