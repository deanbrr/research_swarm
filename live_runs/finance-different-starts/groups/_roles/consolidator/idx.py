"""Index the round dump: one line per message, plus the top-level keys."""
import json
import sys

path = sys.argv[1]
mode = sys.argv[2] if len(sys.argv) > 2 else "index"
with open(path, encoding="utf-8") as fh:
    doc = json.load(fh)

msgs = doc["messages"]

if mode == "keys":
    print("top-level keys:", list(doc.keys()))
    for k, v in doc.items():
        if k != "messages":
            print(k, "=", json.dumps(v)[:2000])
    allkeys = {}
    for m in msgs:
        for k in m:
            allkeys[k] = allkeys.get(k, 0) + 1
    print("message keys:", allkeys)
    print("n messages:", len(msgs))

elif mode == "index":
    for m in msgs:
        ev = m.get("evidence") or {}
        evk = ",".join(sorted(ev.keys()))
        print("%s | %-10s | %-10s | %-12s | ch=%-6s | tgt=%s %s %s | ev=%s" % (
            m.get("id"), m.get("kind"), m.get("status"), m.get("author"),
            m.get("channel"), m.get("target", ""), m.get("verdict", ""),
            m.get("lens", ""), evk))
        print("    Q:", (m.get("subtask") or "")[:300])

elif mode == "full":
    ids = set(sys.argv[3].split(","))
    for m in msgs:
        if m.get("id") in ids:
            print(json.dumps(m, indent=1, ensure_ascii=False))
            print("=" * 100)
