"""Check a digest draft against the round dump: word count, ids that exist, kinds/status of cited ids,
and the scores it states against the host-written evidence of the cited messages."""
import json
import re
import sys

digest_path = sys.argv[1]
dump_path = sys.argv[2]

text = open(digest_path, encoding="utf-8").read()
doc = json.load(open(dump_path, encoding="utf-8"))
by_id = {m["id"]: m for m in doc["messages"]}

# ---- word counts
raw_tokens = text.split()
prose = [t for t in raw_tokens if re.search(r"[A-Za-z0-9]", t)]  # drops '-', '|', '|---|', '##', '+'
print("wc -w style tokens:", len(raw_tokens))
print("tokens holding a letter or digit (words):", len(prose))
sec = None
counts = {}
for line in text.splitlines():
    if line.startswith("## "):
        sec = line[3:]
        continue
    key = sec or "(header)"
    counts[key] = counts.get(key, 0) + len([t for t in line.split() if re.search(r"[A-Za-z0-9]", t)])
for k, v in counts.items():
    print("  %4d  %s" % (v, k))

# ---- ids
ids = re.findall(r"M\d{6}", text)
# expand ranges like M000110-M000117
for a, b in re.findall(r"(M\d{6})-(M\d{6})", text):
    for n in range(int(a[1:]), int(b[1:]) + 1):
        ids.append("M%06d" % n)
uniq = sorted(set(ids))
missing = [i for i in uniq if i not in by_id]
print("distinct message ids cited:", len(uniq), "missing:", missing)
allmsg = sorted(by_id)
evidence_kinds = ("result", "fact", "dead_end", "method", "source")
not_cited = [i for i in allmsg if i not in uniq]
print("messages not cited in the digest (%d):" % len(not_cited))
for i in not_cited:
    m = by_id[i]
    print("   ", i, m["kind"], m["status"], m.get("author"), "|", m["subtask"][:90])

print()
print("cited ids with kind/status/author/score:")
for i in uniq:
    m = by_id[i]
    ev = m.get("evidence") or {}
    sc = ev.get("score")
    print("   %s %-10s %-10s %-24s split=%-9s score=%s health=%s" % (
        i, m["kind"], m["status"], m.get("author"), ev.get("split"),
        ("%.4f" % sc) if isinstance(sc, (int, float)) else sc, ev.get("health_ok")))
