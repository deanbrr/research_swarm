import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))
art = open(sys.argv[2], encoding="utf-8").read()
norm = " ".join(art.split())
for k, lim in (("subtask", 300), ("result", 2400), ("rationale", 1500)):
    print(k, len(d[k]), "limit", lim, "OK" if len(d[k]) <= lim else "TOO LONG by %d" % (len(d[k]) - lim))
print("refs", len(d["refs"]))
for q in d["evidence"]["quotes"]:
    qq = " ".join(q.split())
    print(len(qq), qq in norm, "|", qq[:70])
print("command", len(d["evidence"]["command"]))
