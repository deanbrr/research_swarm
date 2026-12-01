"""Write the round dump as compact text batches for reading in full."""
import json
import sys

path = sys.argv[1]
lo = int(sys.argv[2])
hi = int(sys.argv[3])
out = sys.argv[4]
with open(path, encoding="utf-8") as fh:
    doc = json.load(fh)

lines = []
for m in doc["messages"]:
    n = int(m["id"][1:])
    if n < lo or n > hi:
        continue
    lines.append("#" * 110)
    head = "%s  kind=%s  status=%s  author=%s  channel=%s" % (
        m["id"], m["kind"], m["status"], m.get("author"), m.get("channel"))
    if m.get("target"):
        head += "  target=%s verdict=%s lens=%s" % (m.get("target"), m.get("verdict"), m.get("lens"))
    if m.get("confidence") is not None:
        head += "  confidence=%s" % m.get("confidence")
    if m.get("supersedes"):
        head += "  supersedes=%s" % m.get("supersedes")
    lines.append(head)
    lines.append("SUBTASK: " + (m.get("subtask") or ""))
    lines.append("RESULT: " + (m.get("result") or ""))
    lines.append("RATIONALE: " + (m.get("rationale") or ""))
    lines.append("REFS: " + ", ".join(m.get("refs") or []))
    ev = m.get("evidence") or {}
    evc = {}
    for k, v in ev.items():
        if k in ("quotes", "quotes_verified", "artifact_sha256"):
            continue
        if k == "metrics" and isinstance(v, dict):
            evc[k] = {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()
                      if kk in ("turnover", "gross_exposure", "active_fraction", "gross_sharpe")}
        else:
            evc[k] = v
    lines.append("EVIDENCE: " + json.dumps(evc, ensure_ascii=False))
    if ev.get("quotes_verified") is not None:
        lines.append("QUOTES_VERIFIED: %s  (n quotes=%d)" % (ev.get("quotes_verified"), len(ev.get("quotes") or [])))
    if m.get("verdicts"):
        for v in m["verdicts"]:
            lines.append("VERDICT-ON-THIS: %s %s lens=%s why=%s" % (
                v.get("id"), v.get("verdict"), v.get("lens"), v.get("why")))
    if m.get("cited_by"):
        lines.append("CITED_BY: " + ", ".join(m["cited_by"]))
    if m.get("tags"):
        lines.append("TAGS: " + ", ".join(m["tags"]))

with open(out, "w", encoding="utf-8") as fh:
    fh.write("\n".join(lines) + "\n")
print("wrote", out, "chars", sum(len(x) + 1 for x in lines))
